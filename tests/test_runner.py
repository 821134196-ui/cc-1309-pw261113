"""Tests for the multi-process corruption-aware runner (stdlib unittest)."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from mp_train import core, data, runner


class _TempDirTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="mptest_")
        self.ds = os.path.join(self.tmp, "ds")
        data.generate_dataset(self.ds, count=32)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    @staticmethod
    def _read_json(path):
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)

    @staticmethod
    def _write_json(path, obj):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=1, sort_keys=True)

    def cfg(self, run_dir, **kw):
        base = dict(dataset=self.ds, run_dir=os.path.join(self.tmp, run_dir),
                    steps=20, batch_size=8, workers=3, lr=0.5, seed=7,
                    mode="drop_sample")
        base.update(kw)
        return runner.RunConfig(**base)


# --------------------------------------------------------------------------
# data integrity
# --------------------------------------------------------------------------

class TestCorruptionDetection(_TempDirTest):
    def test_clean_dataset_reads(self):
        result = data.verify_dataset(self.ds)
        self.assertEqual(len(result["good"]), 32)
        self.assertEqual(result["bad"], [])

    def test_each_corruption_kind_is_detected(self):
        for how in data.CORRUPTION_KINDS:
            data.generate_dataset(self.ds, count=32)  # reset
            report = data.corrupt(self.ds, 9, how)
            self.assertEqual(report["uid"], 9)
            self.assertEqual(report["file"], "samples/00009.sample.json")
            self.assertIn(report["reason"],
                          {"missing", "unreadable", "invalid_payload",
                           "checksum_mismatch"})
            payload, bad = data.read_sample(
                self.ds, {"uid": 9, "file": report["file"]})
            self.assertIsNone(payload)
            self.assertEqual(bad["reason"], report["reason"])

    def test_missing_and_checksum_have_expected_reasons(self):
        data.generate_dataset(self.ds, count=32)
        self.assertEqual(data.corrupt(self.ds, 5, "missing")["reason"],
                         "missing")
        data.generate_dataset(self.ds, count=32)
        self.assertEqual(data.corrupt(self.ds, 9, "payload")["reason"],
                         "checksum_mismatch")

    def test_bad_sample_does_not_stop_shard(self):
        """One bad sample in a shard must not suppress the others' gradients."""
        data.corrupt(self.ds, 0, "missing")
        manifest = data.load_manifest(self.ds)
        by_uid = {e["uid"]: e for e in manifest["samples"]}
        batch = [0, 1, 2, 3, 4, 5, 6, 7]
        entries = [by_uid[u] for u in batch]
        out = runner.worker_compute_shard(
            {"root": self.ds, "shard": 0, "worker": 0, "entries": entries,
             "params": core.init_params(7)})
        oks = [r["uid"] for r in out["results"] if r["ok"]]
        bads = [r["uid"] for r in out["results"] if not r["ok"]]
        self.assertEqual(bads, [0])
        self.assertEqual(oks, [1, 2, 3, 4, 5, 6, 7])


# --------------------------------------------------------------------------
# normalization semantics
# --------------------------------------------------------------------------

class TestNormalization(unittest.TestCase):
    def test_mean_and_zero(self):
        self.assertEqual(runner.normalize([2.0, 4.0, 6.0], 3),
                         [2.0 / 3.0, 4.0 / 3.0, 2.0])
        self.assertEqual(runner.normalize([3.0, 3.0], 3), [1.0, 1.0])
        self.assertIsNone(runner.normalize([1.0], 0))

    def test_update_is_lr_times_mean(self):
        params = [0.1, 0.2]
        mean = [1.0, -1.0]
        out = runner.apply_update(params, mean, 0.5)
        self.assertEqual(out, [0.1 - 0.5, 0.2 + 0.5])
        self.assertEqual(runner.apply_update(params, None, 0.5), params)


class TestModes(_TempDirTest):
    def _summary(self, run_dir):
        return self._read_json(os.path.join(run_dir, "summary.json"))

    def test_clean_runs_identical_across_modes_and_workers(self):
        a = self.cfg("a", mode="drop_sample", workers=4)
        b = self.cfg("b", mode="rollback_step", workers=1)
        runner.start_run(a)
        runner.start_run(b)
        sa, sb = self._summary(a.run_dir), self._summary(b.run_dir)
        self.assertEqual(sa["params_digest"], sb["params_digest"])
        self.assertEqual(sa["log_seq"], sb["log_seq"])
        self.assertEqual(sa["steps_applied"], 20)
        self.assertEqual(sb["steps_applied"], 20)
        self.assertEqual(sa["excluded_ledger"], [])
        self.assertEqual(sb["excluded_ledger"], [])

    def test_drop_sample_denominator_is_valid_count(self):
        data.corrupt(self.ds, 0, "missing")
        cfg = self.cfg("drop", mode="drop_sample", steps=20, batch_size=8)
        runner.start_run(cfg)
        records = runner.read_log_records(os.path.join(cfg.run_dir, "log.jsonl"))
        steps = [r for r in records if r["type"] == "step"]
        saw_drop = False
        for rec in steps:
            if 0 in rec["batch"]:
                saw_drop = True
                self.assertEqual(rec["status"], "applied")
                self.assertEqual(rec["normalization"]["denominator"],
                                 len(rec["participants"]))
                self.assertEqual(rec["normalization"]["denominator"],
                                 len([u for u in rec["batch"] if u != 0]))
                self.assertNotIn(0, rec["participants"])
                self.assertAlmostEqual(
                    rec["normalization"]["update_scale"],
                    cfg.lr / len(rec["participants"]))
                # excluded names the dropped input
                self.assertEqual([e["uid"] for e in rec["excluded"]], [0])
                self.assertEqual(rec["excluded"][0]["disposition"],
                                 "dropped_bad_sample")
        self.assertTrue(saw_drop)

    def test_rollback_step_has_zero_participants_and_no_update(self):
        data.corrupt(self.ds, 0, "missing")
        cfg = self.cfg("rb", mode="rollback_step", steps=20, batch_size=8)
        runner.start_run(cfg)
        records = runner.read_log_records(os.path.join(cfg.run_dir, "log.jsonl"))
        steps = [r for r in records if r["type"] == "step"]
        saw_rollback = False
        for rec in steps:
            if 0 in rec["batch"]:
                saw_rollback = True
                self.assertEqual(rec["status"], "rolled_back")
                self.assertEqual(rec["participants"], [])
                self.assertEqual(rec["normalization"]["denominator"], 0)
                self.assertEqual(rec["normalization"]["update_scale"], 0.0)
                self.assertIsNone(rec["normalization"]["mean_grad_digest"])
                self.assertEqual(rec["params_before_digest"],
                                 rec["params_after_digest"])
                # every healthy sample of the rolled-back batch is named
                self.assertEqual(len(rec["excluded"]), len(rec["batch"]))
                dispositions = {e["disposition"] for e in rec["excluded"]}
                self.assertEqual(dispositions,
                                 {"rolled_back_bad_sample",
                                  "rolled_back_valid_sample"})
        self.assertTrue(saw_rollback)

    def test_rollback_rolls_back_even_though_peers_computed(self):
        """A worker that computed a partial gradient in a rolled-back step
        leaves that gradient in the audit log but never in the parameters."""
        data.corrupt(self.ds, 0, "missing")
        # batch_size == dataset size guarantees the corrupt sample is in step 0.
        cfg = self.cfg("rb2", mode="rollback_step", steps=1, batch_size=32,
                       workers=2)
        runner.start_run(cfg)
        rec = [r for r in runner.read_log_records(
            os.path.join(cfg.run_dir, "log.jsonl")) if r["type"] == "step"][0]
        self.assertEqual(rec["status"], "rolled_back")
        computed = [p for p in rec["per_sample"] if p["computed"]]
        self.assertTrue(len(computed) >= 1)
        self.assertEqual(rec["params_before_digest"],
                         rec["params_after_digest"])

    def test_both_modes_name_every_input_that_did_not_participate(self):
        data.corrupt(self.ds, 0, "missing")
        data.corrupt(self.ds, 17, "payload")
        for mode in runner.MODES:
            run_dir = os.path.join(self.tmp, mode)
            cfg = self.cfg(mode, mode=mode, steps=20)
            runner.start_run(cfg)
            summary = self._summary(run_dir)
            # uid 0 and 17 are damaged; they must appear in summary as damaged
            damaged = {i["uid"] for i in summary["inputs_never_participating"]
                       if i["damaged"]}
            self.assertEqual(damaged, {0, 17})
            ledger_uids = {e["uid"] for e in summary["excluded_ledger"]}
            self.assertIn(0, ledger_uids)
            self.assertIn(17, ledger_uids)


# --------------------------------------------------------------------------
# crash / restart
# --------------------------------------------------------------------------

class TestCrashRestart(_TempDirTest):
    def _summary(self, run_dir):
        return self._read_json(os.path.join(run_dir, "summary.json"))

    def _crash_resume(self, mode, crash_at, resume_workers):
        data.corrupt(self.ds, 5, "missing")
        ref_cfg = self.cfg("ref_" + mode, mode=mode, steps=20, workers=4)
        ref = runner.start_run(ref_cfg)["summary"]

        crash_dir = os.path.join(self.tmp, "crash_" + mode)
        cfg = self.cfg("crash_" + mode, mode=mode, steps=20, workers=4)
        # Simulated crash: log record durable, checkpoint not yet written.
        # start_run calls os._exit(9); run it in a subprocess instead so the
        # test process survives.
        proc = subprocess.run(
            [sys.executable, "-m", "mp_train.cli", "run",
             "--dir", self.ds, "--run-dir", crash_dir, "--steps", "20",
             "--batch-size", "8", "--workers", "4", "--mode", mode,
             "--crash-after-step", str(crash_at)],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 9, proc.stderr)
        # log has crash_at+2 records (header + steps 0..crash_at); checkpoint
        # sits at crash_at.
        log_lines = len(runner.read_log_records(os.path.join(crash_dir, "log.jsonl")))
        self.assertEqual(log_lines, crash_at + 2)
        cp = runner.load_checkpoint(crash_dir)
        self.assertEqual(cp["step"], crash_at)

        result = runner.resume_run(crash_dir, workers_override=resume_workers)
        report = result["restart_report"]
        self.assertEqual(report["resumed_at_step"], crash_at)
        self.assertEqual(report["uncommitted_log_records_discarded"], 1)
        self.assertIn(5, report["prior_inputs_not_participating"])
        self.assertIn(5, {e["uid"] for e in report["prior_excluded_ledger"]})
        self.assertEqual(report["workers_used_now"], resume_workers)

        final = self._summary(crash_dir)
        self.assertEqual(final["checkpoint_step"], 20)
        self.assertEqual(final["log_seq"], 21)
        self.assertEqual(final["params_digest"], ref["params_digest"])
        # nothing is silently skipped: summary accounts for every uid
        scheduled = set()
        for rec in runner.read_log_records(os.path.join(crash_dir, "log.jsonl")):
            if rec["type"] == "step":
                scheduled.update(rec["batch"])
        self.assertEqual(len(scheduled), 32)
        return final, report

    def test_drop_sample_crash_resume_matches_reference(self):
        self._crash_resume("drop_sample", 9, 2)

    def test_rollback_crash_resume_matches_reference(self):
        self._crash_resume("rollback_step", 9, 2)

    def test_fully_corrupt_batch_makes_no_update_in_both_modes(self):
        data.generate_dataset(self.ds, count=8)
        for uid in range(8):
            data.corrupt(self.ds, uid, "missing")
        init = core.digest_values(core.init_params(7))
        expected_status = {"drop_sample": "no_update",
                          "rollback_step": "rolled_back"}
        for mode in runner.MODES:
            cfg = self.cfg("full_" + mode, mode=mode, steps=3, batch_size=8,
                           workers=4)
            runner.start_run(cfg)
            summary = self._summary(cfg.run_dir)
            self.assertEqual(summary["params_digest"], init)
            steps = [r for r in runner.read_log_records(
                os.path.join(cfg.run_dir, "log.jsonl")) if r["type"] == "step"]
            for rec in steps:
                self.assertEqual(rec["status"], expected_status[mode])
                self.assertEqual(rec["normalization"]["denominator"], 0)
                self.assertEqual(rec["normalization"]["update_scale"], 0.0)
                self.assertEqual(rec["params_before_digest"],
                                 rec["params_after_digest"])
                self.assertEqual(len(rec["excluded"]), 8)

    def test_resume_twice_after_completion_is_noop(self):
        cfg = self.cfg("done", steps=4, workers=2)
        runner.start_run(cfg)
        first = self._summary(cfg.run_dir)
        result = runner.resume_run(cfg.run_dir)
        self.assertEqual(result["summary"]["params_digest"],
                         first["params_digest"])
        self.assertEqual(result["summary"]["log_seq"], first["log_seq"])


class TestRejections(_TempDirTest):
    def test_worker_count_change_allowed_but_mode_change_denied(self):
        cfg = self.cfg("x", mode="drop_sample", steps=4, workers=2)
        runner.start_run(cfg)
        # Same semantics, different worker count: allowed.
        runner.resume_run(cfg.run_dir, workers_override=7)
        # Mode change: rejected.
        stored = self._read_json(os.path.join(cfg.run_dir, "run_config.json"))
        stored["mode"] = "rollback_step"
        self._write_json(os.path.join(cfg.run_dir, "run_config.json"), stored)
        with self.assertRaises(ValueError):
            runner.resume_run(cfg.run_dir)

    def test_manifest_change_since_checkpoint_rejected(self):
        cfg = self.cfg("x", steps=2, workers=2)
        runner.start_run(cfg)
        # Structural change (manifest) is rejected outright.
        manifest_path = os.path.join(self.ds, "manifest.json")
        manifest = self._read_json(manifest_path)
        manifest["count"] = manifest["count"] - 1
        self._write_json(manifest_path, manifest)
        with self.assertRaises(ValueError):
            runner.resume_run(cfg.run_dir, workers_override=2)

    def test_damage_between_checkpoint_and_resume_is_ledgered(self):
        data.corrupt(self.ds, 0, "missing")
        crash_dir = os.path.join(self.tmp, "mid")
        proc = subprocess.run(
            [sys.executable, "-m", "mp_train.cli", "run",
             "--dir", self.ds, "--run-dir", crash_dir, "--steps", "20",
             "--batch-size", "8", "--workers", "2", "--mode", "drop_sample",
             "--crash-after-step", "3"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 9, proc.stderr)
        # Damage one more sample that is scheduled in a later step.
        plan = runner.plan_from_disk(crash_dir)
        later = [u for b in plan["batches"][4:] for u in b]
        victim = later[0]
        data.generate_dataset(self.ds, count=32)  # reset then re-damage
        data.corrupt(self.ds, 0, "missing")
        data.corrupt(self.ds, victim, "payload")
        result = runner.resume_run(crash_dir, workers_override=2)
        final = result["summary"]
        ledger = {(e["step"], e["uid"]) for e in final["excluded_ledger"]}
        self.assertTrue(any(uid == victim for _s, uid in ledger))
        reasons = {e["reason"] for e in final["excluded_ledger"]
                   if e["uid"] == victim}
        self.assertIn("checksum_mismatch", reasons)
        damaged = {i["uid"] for i in final["inputs_never_participating"]
                   if i["damaged"]}
        self.assertIn(victim, damaged)

    def test_torn_log_tail_is_truncated_and_counted(self):
        """A kill mid-append can leave a half-written final line. Resume
        must drop it (and report it), not choke on it, and must not treat
        corruption in the middle of the log as recoverable."""
        cfg = self.cfg("torn", steps=4, workers=2)
        runner.start_run(cfg)
        log_path = os.path.join(cfg.run_dir, "log.jsonl")
        # Append a half-written record (no trailing newline, truncated JSON).
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write('{"type": "step", "step": 12, "ba')
        result = runner.resume_run(cfg.run_dir, workers_override=2)
        self.assertEqual(result["restart_report"]["uncommitted_log_records_discarded"], 1)
        self.assertEqual(result["summary"]["log_seq"], 5)
        self.assertEqual(result["summary"]["checkpoint_step"], 4)

    def test_mid_log_corruption_is_not_silently_accepted(self):
        cfg = self.cfg("midbad", steps=4, workers=2)
        runner.start_run(cfg)
        log_path = os.path.join(cfg.run_dir, "log.jsonl")
        lines = open(log_path, encoding="utf-8").read().splitlines()
        lines[2] = '{"type": "bogus"}'
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        with self.assertRaises(ValueError):
            runner.resume_run(cfg.run_dir, workers_override=2)

    def test_batch_size_larger_than_dataset_rejected(self):
        with self.assertRaises(ValueError):
            runner.build_plan(data.load_manifest(self.ds),
                              self.cfg("big", batch_size=64))

    def test_deterministic_plan_rebuild(self):
        cfg = self.cfg("p", steps=10, batch_size=8)
        plan1 = runner.build_plan(data.load_manifest(self.ds), cfg)
        plan2 = runner.build_plan(data.load_manifest(self.ds), cfg)
        self.assertEqual(plan1, plan2)
        self.assertEqual(len(plan1["batches"]), 10)


if __name__ == "__main__":
    unittest.main()
