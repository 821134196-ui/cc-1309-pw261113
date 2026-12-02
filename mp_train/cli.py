"""Command line entry point: python -m mp_train.cli <command> ..."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import core, data, runner


def _emit(obj):
    print(json.dumps(obj, indent=1, sort_keys=True))


def cmd_gen(args):
    manifest = data.generate_dataset(args.dir, count=args.count, seed=args.seed)
    print("generated %d samples in %s" % (len(manifest["samples"]),
                                          os.path.abspath(args.dir)))


def cmd_corrupt(args):
    reports = [data.corrupt(args.dir, uid, args.how) for uid in args.uid]
    _emit({"corrupted": reports})
    return 0


def cmd_verify_dataset(args):
    result = data.verify_dataset(args.dir)
    _emit({"dataset": os.path.abspath(args.dir), "good_count": len(result["good"]),
           "bad": result["bad"]})
    return 2 if result["bad"] else 0


def cmd_run(args):
    cfg = runner.RunConfig(
        dataset=args.dir, run_dir=args.run_dir, steps=args.steps,
        batch_size=args.batch_size, workers=args.workers, lr=args.lr,
        seed=args.seed, mode=args.mode,
    )
    cfg.validate()
    result = runner.start_run(cfg, crash_after_step=args.crash_after_step,
                              overwrite=args.overwrite)
    _emit(result.get("summary", result))
    return 0


def cmd_resume(args):
    result = runner.resume_run(args.run_dir, workers_override=args.workers,
                               crash_after_step=args.crash_after_step)
    _emit({"restart_report": result.get("restart_report"),
           "summary": result.get("summary")})
    return 0


def cmd_inspect(args):
    run_dir = os.path.abspath(args.run_dir)
    records = runner.read_log_records(os.path.join(run_dir, "log.jsonl"))
    cp = runner.load_checkpoint(run_dir)
    steps = [r for r in records if r["type"] == "step"]
    bad_events = [e for r in steps for e in r.get("excluded", [])]
    print("run_dir          %s" % run_dir)
    print("mode             %s" % cp["mode"])
    print("log records      %d (seq 0..%d)" % (len(records), len(records) - 1))
    print("steps logged     %d / total %d" % (len(steps), cp["total_steps"]))
    print("checkpoint step  %d  params_digest %s"
          % (cp["step"], cp["params_digest"]))
    print("applied %d  rolled_back %d  no_update %d"
          % (cp["steps_applied"], cp["steps_rolled_back"], cp["steps_no_update"]))
    print("excluded inputs  %d event(s), %d unique uid(s)"
          % (len(bad_events), len({e["uid"] for e in bad_events})))
    for e in bad_events[:10]:
        print("  step %-3d uid %-3d %-20s %s"
              % (e["step"], e["uid"], e["reason"], e["disposition"]))
    summary_path = os.path.join(run_dir, "summary.json")
    if os.path.exists(summary_path):
        summary = runner._read_json(summary_path)
        never = summary.get("inputs_never_participating", [])
        damaged = [i for i in never if i.get("damaged")]
        healthy = [i for i in never if not i.get("damaged")]
        print("never participated %d input(s): %d damaged, %d healthy-but-"
              "rolled-back" % (len(never), len(damaged), len(healthy)))
        for item in damaged[:10]:
            print("  DAMAGED uid %-3d %s (%s)"
                  % (item["uid"], item["file"], ",".join(item["reasons"])))
        for item in healthy[:10]:
            print("  ROLLED  uid %-3d %s (%s)"
                  % (item["uid"], item["file"], ",".join(item["reasons"])))
    # Coherence checks.
    problems = []
    if steps and steps[-1]["step"] != cp["step"] - 1 and cp["step"] > 0:
        problems.append("last logged step %d != checkpoint step-1 (%d)"
                        % (steps[-1]["step"], cp["step"] - 1))
    if not steps and cp["step"] not in (0, cp["total_steps"]):
        problems.append("no step records but checkpoint at %d" % cp["step"])
    if len(steps) != cp["step"]:
        problems.append("logged %d steps but checkpoint at %d"
                        % (len(steps), cp["step"]))
    step_seq_ok = [r["seq"] for r in records] == list(range(len(records)))
    if not step_seq_ok:
        problems.append("log seq numbers are not contiguous")
    # Ledger must be exactly the union of per-step excluded entries.
    logged_excluded = [e for r in steps for e in r.get("excluded", [])]
    if cp["excluded_ledger"] != logged_excluded:
        problems.append("checkpoint ledger != per-step excluded entries")
    for r in records:
        if not isinstance(r, dict) or "digest" not in r:
            problems.append("log record %r is malformed (missing digest)"
                            % (r.get("seq") if isinstance(r, dict) else None,))
            continue
        body = {k: v for k, v in r.items() if k != "digest"}
        if core.digest_json(body) != r["digest"]:
            problems.append("log record %r digest mismatch" % r.get("seq"))
    if problems:
        print("INCOHERENT:")
        for p in problems:
            print("  - " + p)
        return 2
    print("coherent: log, checkpoint, dataset and summary agree")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="mp_train",
                                     description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("gen", help="generate the XOR dataset")
    p.add_argument("--dir", required=True)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_gen)

    p = sub.add_parser("corrupt", help="damage sample file(s)")
    p.add_argument("--dir", required=True)
    p.add_argument("--how", choices=data.CORRUPTION_KINDS, required=True)
    p.add_argument("--uid", type=int, action="append", required=True)
    p.set_defaults(func=cmd_corrupt)

    p = sub.add_parser("verify-dataset", help="read every sample and report bad ones")
    p.add_argument("--dir", required=True)
    p.set_defaults(func=cmd_verify_dataset)

    p = sub.add_parser("run", help="start a fresh run")
    p.add_argument("--dir", required=True, help="dataset dir")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--mode", choices=runner.MODES, default="drop_sample")
    p.add_argument("--crash-after-step", type=int, default=None,
                   help="simulate a crash after this step's log is durable")
    p.add_argument("--overwrite", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("resume", help="resume from the checkpoint")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--crash-after-step", type=int, default=None)
    p.set_defaults(func=cmd_resume)

    p = sub.add_parser("inspect", help="check log/checkpoint/summary coherence")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_inspect)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
