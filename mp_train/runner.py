"""Multi-process training runner with corruption-aware step aggregation.

Invariants:
  * Workers read each assigned sample independently, verify its checksum, and
    return raw per-sample gradient sums / losses plus bad-sample reports.  A
    worker keeps processing the rest of its shard after one bad sample; it
    never normalizes and never mutates shared state.
  * The coordinator applies exactly one update rule:
        update = -lr * (sum of participating gradients) / D
    with D = number of participating samples.
      - drop_sample  : participating = valid samples in the batch, D = n_valid
                       (0 valid -> step is logged as no_update, no update).
      - rollback_step: if any sample is bad, participating = none and the
                       step is fully rolled back (D = 0, no update).
    For clean batches both modes take the identical path, so a corruption-free
    run is bit-for-bit reproducible across modes, worker counts and restarts.
  * Auditability: a chained JSONL log records every step (batch, participants,
    every excluded input with reason, raw sums, denominator, update scale,
    parameter digests, probe loss).  `excluded_ledger` names every input that
    did not participate.  Checkpoints are written atomically after each step.
  * Restart recovery: the checkpoint records how many log records were
    committed.  A crash between the durable log write and the checkpoint
    leaves an uncommitted record; resume truncates it and replays that step
    from the checkpoint.  The restart report lists the discarded record count
    and all inputs that did not participate before the restart.
  * The run config digest excludes `workers`: process count must not change
    the numerical meaning of a run, and may change across a restart.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from dataclasses import dataclass

from . import core, data

MODES = ("drop_sample", "rollback_step")

_START_METHOD = "fork" if "fork" in mp.get_all_start_methods() else "spawn"

PROBE = [(0.0, 0.0, 0), (0.0, 1.0, 1), (1.0, 0.0, 1), (1.0, 1.0, 0)]


# --------------------------------------------------------------------------
# config / plan
# --------------------------------------------------------------------------

@dataclass
class RunConfig:
    dataset: str = ""
    run_dir: str = ""
    steps: int = 200
    batch_size: int = 8
    workers: int = 4
    lr: float = 0.5
    seed: int = 7
    mode: str = "drop_sample"

    def validate(self) -> None:
        if not self.dataset:
            raise ValueError("dataset path is required")
        if not self.run_dir:
            raise ValueError("run_dir is required")
        if self.mode not in MODES:
            raise ValueError("mode must be one of %r, got %r" % (MODES, self.mode))
        if self.steps <= 0:
            raise ValueError("steps must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.workers <= 0:
            raise ValueError("workers must be > 0")
        if not (math.isfinite(self.lr) and self.lr > 0):
            raise ValueError("lr must be a positive finite number")

    def to_dict(self) -> dict:
        return {
            "dataset": os.path.abspath(self.dataset),
            "steps": int(self.steps),
            "batch_size": int(self.batch_size),
            "workers": int(self.workers),
            "lr": float(self.lr),
            "seed": int(self.seed),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, obj: dict, run_dir: str) -> "RunConfig":
        cfg = cls(
            dataset=obj["dataset"], run_dir=run_dir, steps=obj["steps"],
            batch_size=obj["batch_size"], workers=obj["workers"],
            lr=obj["lr"], seed=obj["seed"], mode=obj["mode"],
        )
        cfg.validate()
        return cfg

    def semantic_digest(self) -> str:
        """Numerical identity of the run: everything except process count."""
        d = self.to_dict()
        d.pop("workers")
        return core.digest_json(d)


def build_plan(manifest: dict, config: RunConfig) -> dict:
    uids = [e["uid"] for e in manifest["samples"]]
    if config.batch_size > len(uids):
        raise ValueError("batch_size %d > dataset size %d"
                         % (config.batch_size, len(uids)))
    rng = random.Random(config.seed)
    batches = []
    cursor = []
    for _step in range(config.steps):
        if not cursor:
            cursor = list(uids)
            rng.shuffle(cursor)
        batches.append(cursor[: config.batch_size])
        cursor = cursor[config.batch_size:]
    body = {"steps": config.steps, "batch_size": config.batch_size,
            "batches": batches, "seed": config.seed}
    return dict(body, digest=core.digest_json(body))


def _plan_body(plan: dict) -> dict:
    return {"steps": plan["steps"], "batch_size": plan["batch_size"],
            "batches": plan["batches"], "seed": plan["seed"]}


def plan_from_disk(run_dir: str) -> dict:
    plan = _read_json(os.path.join(run_dir, "plan.json"))
    if core.digest_json(_plan_body(plan)) != plan.get("digest"):
        raise ValueError("plan.json digest mismatch: file is corrupt")
    return plan


# --------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------

def worker_compute_shard(task: dict) -> dict:
    """Compute one shard.  Top-level function so it is picklable.

    Never normalizes; never raises for a bad sample; always reports the
    remaining samples in the shard.
    """
    root = task["root"]
    shard = task["shard"]
    worker = task["worker"]
    params = task["params"]
    results = []
    for entry in task["entries"]:
        uid = entry["uid"]
        payload, bad = data.read_sample(root, entry)
        if bad is not None:
            results.append({
                "uid": uid, "file": entry["file"], "ok": False,
                "shard": shard, "worker": worker,
                "bad": dict(bad, shard=shard, worker=worker),
            })
            continue
        try:
            grad, loss = core.sample_grad_loss(
                params, payload["x"][0], payload["x"][1], payload["y"])
        except Exception as exc:  # model-side failure is still a bad report
            results.append({
                "uid": uid, "file": entry["file"], "ok": False,
                "shard": shard, "worker": worker,
                "bad": {"uid": uid, "file": entry["file"],
                        "reason": "worker_error",
                        "detail": "%s: %s" % (type(exc).__name__, exc),
                        "shard": shard, "worker": worker},
            })
            continue
        results.append({"uid": uid, "file": entry["file"], "ok": True,
                        "loss": loss, "grad": grad, "shard": shard,
                        "worker": worker})
    return {"shard": shard, "worker": worker, "results": results}


def split_shards(batch, workers):
    shards = [[] for _ in range(workers)]
    for i, uid in enumerate(batch):
        shards[i % workers].append(uid)
    return [s for s in shards if s]


# --------------------------------------------------------------------------
# normalization: the single update rule, shared by both modes
# ------------------------------------------------------------------

def normalize(grad_sum, count: int):
    if count == 0:
        return None
    return [v / count for v in grad_sum]


def apply_update(params, mean_grad, lr):
    if mean_grad is None:
        return list(params)
    return [p - lr * g for p, g in zip(params, mean_grad)]


def evaluate_probe(params) -> dict:
    losses = []
    for x0, x1, y in PROBE:
        p, _h, _z = core.forward(params, x0, x1)
        losses.append(core.bce_loss(p, y))
    return {"loss": sum(losses) / len(losses),
            "digest": core.digest_values(losses),
            "params_digest": core.digest_values(params)}


def _aggregate(config, worker_results, batch):
    """Turn raw worker output into a decision.  Normalization happens only here.

    Gradients and losses are accumulated strictly in *batch order*, never in
    shard/worker order, so the floating point sum does not depend on how the
    batch was sharded.  This is what makes the result independent of the
    worker count.
    """
    by_uid = {}
    for shard_out in worker_results:
        for r in shard_out["results"]:
            if r["uid"] in by_uid:
                raise RuntimeError("duplicate worker result for uid %r"
                                   % (r["uid"],))
            by_uid[r["uid"]] = r
    if set(by_uid) != set(batch):
        raise RuntimeError("worker results do not cover the batch")

    per_sample = []
    bad = []
    for uid in batch:
        r = by_uid[uid]
        if r["ok"]:
            per_sample.append({
                "uid": uid, "file": r["file"], "shard": r["shard"],
                "worker": r["worker"], "computed": True,
                "loss": r["loss"], "grad_digest": core.digest_values(r["grad"]),
            })
        else:
            b = dict(r["bad"])
            bad.append(b)
            per_sample.append({
                "uid": uid, "file": r["file"], "shard": r["shard"],
                "worker": r["worker"], "computed": False,
                "reason": b["reason"], "detail": b.get("detail", ""),
            })

    grad_sum = [0.0] * core.N_PARAMS
    loss_sum = 0.0
    for uid in batch:  # deterministic accumulation order
        r = by_uid[uid]
        if r["ok"]:
            for i, v in enumerate(r["grad"]):
                grad_sum[i] += v
            loss_sum += r["loss"]

    valid = [r for r in per_sample if r["computed"]]
    if config.mode == "drop_sample" or not bad:
        # Same rule for drop_sample always, and for clean rollback_step
        # batches: mean over every participating sample.
        denominator = len(valid)
        return {
            "status": "applied" if denominator else "no_update",
            "participants": [r["uid"] for r in valid],
            "denominator": denominator,
            "denominator_kind": "valid_samples",
            "grad_sum": grad_sum, "loss_sum": loss_sum,
            "mean_grad": normalize(grad_sum, denominator),
            "per_sample": per_sample, "bad": bad,
        }

    # rollback_step with at least one bad sample.  Valid workers may already
    # have computed local gradients; keep them in the log for auditability,
    # but apply none of them.
    return {
        "status": "rolled_back",
        "participants": [],
        "denominator": 0,
        "denominator_kind": "rolled_back",
        "grad_sum": grad_sum, "loss_sum": loss_sum,
        "mean_grad": None, "per_sample": per_sample, "bad": bad,
    }


def step_ledger_entries(config, step, batch, decision, by_uid):
    """Every input of this step that did not participate, with the reason."""
    entries = []
    bad_uids = [b["uid"] for b in decision["bad"]]
    if config.mode == "drop_sample":
        for b in decision["bad"]:
            entries.append({
                "step": step, "uid": b["uid"], "file": b["file"],
                "reason": b["reason"], "detail": b.get("detail", ""),
                "shard": b.get("shard"), "worker": b.get("worker"),
                "disposition": "dropped_bad_sample",
            })
        return entries
    if decision["status"] != "rolled_back":
        return entries
    culprits = ",".join(str(u) for u in sorted(bad_uids))
    by_bad = {b["uid"]: b for b in decision["bad"]}
    for uid in batch:
        if uid in by_bad:
            b = by_bad[uid]
            entries.append({
                "step": step, "uid": uid, "file": b["file"],
                "reason": b["reason"], "detail": b.get("detail", ""),
                "shard": b.get("shard"), "worker": b.get("worker"),
                "disposition": "rolled_back_bad_sample",
            })
        else:
            entries.append({
                "step": step, "uid": uid, "file": by_uid[uid]["file"],
                "reason": "step_rolled_back",
                "detail": "batch contained corrupt sample(s): %s" % culprits,
                "shard": None, "worker": None,
                "disposition": "rolled_back_valid_sample",
            })
    return entries


# --------------------------------------------------------------------------
# durable files
# --------------------------------------------------------------------------

def _atomic_write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dfd = os.open(os.path.dirname(path) or ".", os.O_DIRECTORY)
    except OSError:
        return
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _read_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _load_log(path: str, tolerant_tail: bool = False):
    """Parse the log.

    A process killed during the append can leave a torn final line (no
    trailing newline / truncated JSON).  With `tolerant_tail=True` only a
    *tail* of unparseable data is tolerated; corruption followed by a
    parseable record is a real error and still raises.  Returns
    (records, torn_lines).
    """
    if not os.path.exists(path):
        return [], 0
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    records = []
    torn = 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if tolerant_tail and i == len(lines) - 1:
                torn = 1
                break
            raise ValueError("log line %d is not valid JSON: %r"
                             % (i + 1, line[:80]))
    return records, torn


class Log:
    def __init__(self, path: str, records):
        self.path = path
        self.records = list(records)

    def append(self, record: dict) -> dict:
        prev = self.records[-1]["digest"] if self.records else ""
        record = dict(record)
        record["prev"] = prev
        record["seq"] = len(self.records)
        record["digest"] = core.digest_json(
            {k: v for k, v in record.items() if k != "digest"})
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        self.records.append(record)
        return record


def read_log_records(path: str, tolerant_tail: bool = False):
    """Convenience wrapper returning just the parsed records."""
    return _load_log(path, tolerant_tail=tolerant_tail)[0]


def _truncate_log(path: str, keep: int) -> int:
    """Drop records beyond `keep` plus any torn tail.  Returns count dropped."""
    records, torn = _load_log(path, tolerant_tail=True)
    if len(records) <= keep and not torn:
        return 0
    discarded = (len(records) - keep) + torn
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records[:keep]:
            fh.write(json.dumps(rec, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return discarded


def _checkpoint_path(run_dir):
    return os.path.join(run_dir, "checkpoint.json")


def _checkpoint_state(config, plan, dataset_digest, step, params, log, ledger,
                      applied, rolled_back, no_update):
    return {
        "format": 1,
        "step": step,                        # next step to run
        "total_steps": config.steps,
        "params": [float(p) for p in params],
        "params_digest": core.digest_values(params),
        "dataset_digest": dataset_digest,
        "plan_digest": plan["digest"],
        "semantic_config_digest": config.semantic_digest(),
        "mode": config.mode,
        "log_seq": len(log.records),
        "log_head_digest": log.records[-1]["digest"] if log.records else "",
        "excluded_ledger": ledger,
        "steps_applied": applied,
        "steps_rolled_back": rolled_back,
        "steps_no_update": no_update,
    }


def load_checkpoint(run_dir):
    path = _checkpoint_path(run_dir)
    if not os.path.exists(path):
        raise FileNotFoundError("no checkpoint in %s" % (run_dir,))
    cp = _read_json(path)
    if cp.get("format") != 1:
        raise ValueError("unsupported checkpoint format %r" % (cp.get("format"),))
    if core.digest_values(cp["params"]) != cp["params_digest"]:
        raise ValueError("checkpoint parameter digest mismatch")
    if not (0 <= cp["step"] <= cp["total_steps"]):
        raise ValueError("checkpoint step out of range: %r" % (cp["step"],))
    return cp


# --------------------------------------------------------------------------
# orchestration
# ------------------------------------------------------------------

def _make_pool(workers):
    return mp.get_context(_START_METHOD).Pool(processes=workers)


def _run_step(pool, config, batch, by_uid, params):
    entries = [by_uid[uid] for uid in batch]
    shards = split_shards(entries, min(config.workers, len(entries)))
    tasks = [{"root": config.dataset, "shard": i, "worker": i,
              "entries": shard, "params": tuple(params)}
             for i, shard in enumerate(shards)]
    return pool.map(worker_compute_shard, tasks)


def start_run(config: RunConfig, crash_after_step=None, overwrite=False) -> dict:
    config.validate()
    manifest = data.load_manifest(config.dataset)
    dataset_digest = data.manifest_fingerprint(manifest)
    plan = build_plan(manifest, config)
    probe0 = evaluate_probe(core.init_params(config.seed))

    if os.path.exists(config.run_dir):
        if os.listdir(config.run_dir) and not overwrite:
            raise FileExistsError(
                "run dir %s is not empty (resume it or pass overwrite=True)"
                % (config.run_dir,))
    os.makedirs(config.run_dir, exist_ok=True)
    for name in ("checkpoint.json", "log.jsonl", "summary.json",
                 "restart_report.json", "checkpoint.json.tmp"):
        p = os.path.join(config.run_dir, name)
        if os.path.exists(p):
            os.unlink(p)
    _atomic_write_json(os.path.join(config.run_dir, "run_config.json"),
                       config.to_dict())
    _atomic_write_json(os.path.join(config.run_dir, "plan.json"), plan)

    params = core.init_params(config.seed)
    log = Log(os.path.join(config.run_dir, "log.jsonl"), [])
    log.append({
        "type": "run",
        "run_id": os.path.basename(os.path.normpath(config.run_dir)),
        "config": config.to_dict(),
        "semantic_config_digest": config.semantic_digest(),
        "dataset_digest": dataset_digest,
        "plan_digest": plan["digest"],
        "mode": config.mode,
        "total_steps": config.steps,
        "params_digest": core.digest_values(params),
        "probe_loss": probe0["loss"],
        "probe_digest": probe0["digest"],
        "workers": config.workers,
        "start_method": _START_METHOD,
        "created": time.time(),
    })
    _atomic_write_json(
        _checkpoint_path(config.run_dir),
        _checkpoint_state(config, plan, dataset_digest, 0, params, log, [],
                          0, 0, 0))
    return _loop(config, plan, manifest, dataset_digest, params, log, [],
                 0, crash_after_step, prior_cp=None)


def resume_run(run_dir: str, workers_override=None,
               crash_after_step=None) -> dict:
    run_dir = os.path.abspath(run_dir)
    stored = _read_json(os.path.join(run_dir, "run_config.json"))
    config = RunConfig.from_dict(stored, run_dir)
    if workers_override is not None:
        if int(workers_override) <= 0:
            raise ValueError("workers must be > 0")
        config.workers = int(workers_override)
    plan = plan_from_disk(run_dir)
    manifest = data.load_manifest(config.dataset)
    dataset_digest = data.manifest_fingerprint(manifest)
    cp = load_checkpoint(run_dir)
    if cp["dataset_digest"] != dataset_digest:
        raise ValueError("dataset changed since checkpoint: %s != %s"
                         % (cp["dataset_digest"], dataset_digest))
    if cp["plan_digest"] != plan["digest"]:
        raise ValueError("plan changed since checkpoint")
    if cp["semantic_config_digest"] != config.semantic_digest():
        raise ValueError("numerical run config changed since checkpoint")
    if cp["mode"] != config.mode:
        raise ValueError("mode changed since checkpoint")

    log_path = os.path.join(run_dir, "log.jsonl")
    records, torn = _load_log(log_path, tolerant_tail=True)
    discarded = 0
    if len(records) > cp["log_seq"] or torn:
        discarded = _truncate_log(log_path, cp["log_seq"])
        records, _torn = _load_log(log_path, tolerant_tail=True)
    if len(records) != cp["log_seq"]:
        raise ValueError("log has %d records but checkpoint committed %d"
                         % (len(records), cp["log_seq"]))
    if cp["log_head_digest"] and records[-1]["digest"] != cp["log_head_digest"]:
        raise ValueError("log head digest does not match checkpoint")
    for rec in records:
        if not isinstance(rec, dict) or "digest" not in rec:
            raise ValueError("log record %r is malformed (missing digest)"
                             % (rec.get("seq") if isinstance(rec, dict) else None,))
        body = {k: v for k, v in rec.items() if k != "digest"}
        if core.digest_json(body) != rec["digest"]:
            raise ValueError("log record %r digest mismatch" % (rec.get("seq"),))
    if not records or records[0]["type"] != "run":
        raise ValueError("log does not start with a run header")

    prior_params = list(cp["params"])
    report = {
        "type": "restart_report",
        "run_dir": run_dir,
        "resumed_at_step": cp["step"],
        "total_steps": cp["total_steps"],
        "mode": cp["mode"],
        "steps_applied_before": cp["steps_applied"],
        "steps_rolled_back_before": cp["steps_rolled_back"],
        "steps_no_update_before": cp["steps_no_update"],
        "params_digest_at_checkpoint": cp["params_digest"],
        "uncommitted_log_records_discarded": discarded,
        "prior_inputs_not_participating": sorted(
            {e["uid"] for e in cp["excluded_ledger"]}),
        "prior_excluded_ledger": cp["excluded_ledger"],
        "workers_used_now": config.workers,
        "workers_at_checkpoint": stored["workers"],
    }
    _atomic_write_json(os.path.join(run_dir, "restart_report.json"), report)

    if cp["step"] >= cp["total_steps"]:
        records, _torn = _load_log(log_path)
        summary = _build_summary(run_dir, config, cp, records)
        _atomic_write_json(os.path.join(run_dir, "summary.json"), summary)
        return {"restart_report": report, "summary": summary}

    log = Log(log_path, records)
    result = _loop(config, plan, manifest, dataset_digest, prior_params, log,
                   list(cp["excluded_ledger"]), cp["step"], crash_after_step,
                   prior_cp=cp)
    result["restart_report"] = report
    return result


def _loop(config, plan, manifest, dataset_digest, params, log, ledger,
          start_step, crash_after_step, prior_cp):
    by_uid = {e["uid"]: e for e in manifest["samples"]}
    applied = prior_cp["steps_applied"] if prior_cp else 0
    rolled_back = prior_cp["steps_rolled_back"] if prior_cp else 0
    no_update = prior_cp["steps_no_update"] if prior_cp else 0
    pool = _make_pool(min(config.workers, config.batch_size))
    try:
        for step in range(start_step, config.steps):
            batch = plan["batches"][step]
            for uid in batch:
                if uid not in by_uid:
                    raise ValueError("plan references unknown uid %r" % (uid,))
            worker_results = _run_step(pool, config, batch, by_uid, params)
            decision = _aggregate(config, worker_results, batch)
            new_params = apply_update(params, decision["mean_grad"], config.lr)
            probe = evaluate_probe(new_params)
            mean_grad = decision["mean_grad"]
            norm = {
                "denominator": decision["denominator"],
                "denominator_kind": decision["denominator_kind"],
                "update_scale": (0.0 if mean_grad is None
                                 else config.lr / decision["denominator"]),
                "raw_grad_sum_digest": core.digest_values(decision["grad_sum"]),
                "raw_grad_sum_norm": math.sqrt(sum(
                    g * g for g in decision["grad_sum"])),
                "raw_loss_sum": decision["loss_sum"],
                "mean_grad_digest": (None if mean_grad is None
                                     else core.digest_values(mean_grad)),
            }
            step_ledger = step_ledger_entries(config, step, batch, decision,
                                              by_uid)
            record = {
                "type": "step",
                "step": step,
                "mode": config.mode,
                "status": decision["status"],
                "batch": list(batch),
                "participants": decision["participants"],
                "excluded": step_ledger,
                "normalization": norm,
                "per_sample": decision["per_sample"],
                "params_before_digest": core.digest_values(params),
                "params_after_digest": core.digest_values(new_params),
                "probe_loss": probe["loss"],
                "probe_digest": probe["digest"],
            }
            log.append(record)
            ledger.extend(step_ledger)
            if decision["status"] == "applied":
                applied += 1
            elif decision["status"] == "rolled_back":
                rolled_back += 1
            else:
                no_update += 1
            params = new_params
            if crash_after_step is not None and step == crash_after_step:
                # Crash window under test: the step log record is durable but
                # its checkpoint is not.  Resume must discard the one
                # uncommitted record and replay this step from the checkpoint.
                sys.stderr.write(
                    "CRASH INJECTION: log record for step %d is durable, "
                    "checkpoint still at step %d; exiting(9)\n" % (step, step))
                sys.stderr.flush()
                pool.terminate()
                pool.join()
                os._exit(9)
            _atomic_write_json(
                _checkpoint_path(config.run_dir),
                _checkpoint_state(config, plan, dataset_digest, step + 1,
                                  params, log, ledger, applied, rolled_back,
                                  no_update))
    finally:
        try:
            pool.close()
            pool.join()
        except Exception:
            pool.terminate()
    cp = load_checkpoint(config.run_dir)
    summary = _build_summary(config.run_dir, config, cp, log.records)
    _atomic_write_json(os.path.join(config.run_dir, "summary.json"), summary)
    return {"summary": summary}


def _build_summary(run_dir, config, cp, records):
    step_records = [r for r in records if r["type"] == "step"]
    ledger = cp["excluded_ledger"]
    participated = set()
    for rec in step_records:
        participated.update(rec["participants"])
    manifest = data.load_manifest(config.dataset)
    by_uid = {e["uid"]: e for e in manifest["samples"]}
    never = []
    for uid in sorted(by_uid):
        if uid not in participated:
            events = [e for e in ledger if e["uid"] == uid]
            reasons = sorted({e["reason"] for e in events}) or ["not_in_any_batch"]
            # A healthy sample can be absent from `participants` only because
            # every batch that contained it was rolled back; that is an audit
            # fact, not a corruption finding.
            damaged = any(e["disposition"] == "dropped_bad_sample" or
                          e["disposition"] == "rolled_back_bad_sample"
                          for e in events)
            never.append({
                "uid": uid,
                "file": by_uid[uid]["file"],
                "reasons": reasons,
                "events": len(events),
                "damaged": damaged,
            })
    return {
        "type": "summary",
        "run_dir": run_dir,
        "mode": config.mode,
        "steps_total": config.steps,
        "steps_logged": len(step_records),
        "steps_applied": cp["steps_applied"],
        "steps_rolled_back": cp["steps_rolled_back"],
        "steps_no_update": cp["steps_no_update"],
        "checkpoint_step": cp["step"],
        "params_digest": cp["params_digest"],
        "final_probe_loss": (step_records[-1].get("probe_loss")
                             if step_records else None),
        "log_seq": cp["log_seq"],
        "log_head_digest": cp["log_head_digest"],
        "excluded_ledger": ledger,
        "inputs_never_participating": never,
    }


def read_summary(run_dir):
    path = os.path.join(run_dir, "summary.json")
    if not os.path.exists(path):
        return None
    return _read_json(path)
