# mp_train — local multi-process training runner with corruption-aware aggregation

A dependency-free (Python 3.11 stdlib only) demo of a multi-process training
loop where a worker can discover that a sample file it reads is corrupt *after
other workers may already have computed partial gradients for the same batch*.
The two supported reactions have one shared normalization rule, and every
input that did not participate in an update is named in an audit ledger —
including after a crash and restart.

The model is deliberately tiny (2 → 4 tanh → 1 sigmoid, binary cross-entropy)
so the whole numerical story can be exercised in a second on CPU. Everything
is plain Python floats, which makes "worker count must not change the maths"
directly checkable with digests.

## Quick start

```bash
# 1. generate a reproducible XOR dataset (one JSON file per sample)
python3 -m mp_train.cli gen --dir /tmp/ds --count 32

# 2. damage some samples on disk (each mode is detected by the reader)
python3 -m mp_train.cli corrupt --dir /tmp/ds --uid 5  --how missing
python3 -m mp_train.cli corrupt --dir /tmp/ds --uid 9  --how payload   # checksum mismatch
python3 -m mp_train.cli corrupt --dir /tmp/ds --uid 17 --how truncate  # unreadable JSON

# 3. training run. Modes: drop_sample | rollback_step
python3 -m mp_train.cli run --dir /tmp/ds --run-dir /tmp/run_a \
    --steps 40 --batch-size 8 --workers 4 --mode drop_sample

# 4. crash after step 9's log is durable but before its checkpoint,
#    then resume (optionally with a different worker count)
python3 -m mp_train.cli run --dir /tmp/ds --run-dir /tmp/run_b \
    --steps 40 --batch-size 8 --workers 4 --mode rollback_step \
    --crash-after-step 9
python3 -m mp_train.cli resume --run-dir /tmp/run_b --workers 3

# 5. prove that log, checkpoint and summary agree, and see what never
#    participated
python3 -m mp_train.cli inspect --run-dir /tmp/run_b

# dataset-level pre-flight check
python3 -m mp_train.cli verify-dataset --dir /tmp/ds
```

Tests (stdlib `unittest`, no third-party packages):

```bash
python3 -m unittest tests.test_runner -v
```

## Corruption detection

Each sample file stores its payload plus a SHA-256 checksum over the canonical
JSON (`uid`, `x`, `y`). `data.read_sample` reports one of:

| reason              | when                                                       |
|---------------------|------------------------------------------------------------|
| `missing`           | file deleted                                               |
| `unreadable`        | non-UTF-8 / invalid JSON / OS read error / truncation      |
| `invalid_payload`   | wrong schema, `uid` mismatch, non-numeric features, bad `y`|
| `checksum_mismatch` | payload edited without updating the checksum               |

Detection happens in the worker *at read time*, so a file damaged mid-run is
caught on the next step that schedules it. The dataset manifest is **not**
silently trusted: the manifest digest only guards batch planning, the sample
content is guarded by per-file checksums. This is why damage that does not
touch `manifest.json` does not block `resume` — it surfaces as a bad-sample
report in the ledger instead.

## One normalization rule, two modes

Workers only return **raw** per-sample gradient sums (and losses) plus bad
reports. They never divide, never mutate shared state, and a bad sample does
not abort the rest of the shard. All normalization happens once, in
`runner._aggregate`, and always has the form:

```
update = -lr * (Σ gradients of participating samples) / D
```

with `D` = the number of participating samples.

| mode            | a batch with 1 bad sample                        | D                        |
|-----------------|--------------------------------------------------|--------------------------|
| `drop_sample`   | drop only the affected sample(s)                 | number of valid samples  |
| `rollback_step` | undo the whole step; peers' gradients are kept in the log for audit but **not** applied | 0 → no update |

So the two modes differ in *which* samples participate, never in *how* they are
normalized. Consequences that the tests pin down:

* A clean batch takes the **identical** path in both modes (D = batch size),
  so a corruption-free run is bit-for-bit identical across modes and across
  worker counts.
* Gradients and losses are summed strictly in **batch order**, not shard
  order, so the floating-point result does not depend on how a batch was
  sharded. Changing `--workers` across a resume is therefore allowed (it is
  excluded from the numerical config digest).
* A fully corrupt batch yields `no_update` in `drop_sample` and `rolled_back`
  in `rollback_step`; both leave parameters untouched, D = 0, update scale 0.
* `mean_grad_digest` is `null` for a rolled-back step; `update_scale` is
  `lr / D` for applied steps and `0.0` otherwise.

## What the log records

`log.jsonl` is an append-only, hash-chained log (each record carries `prev` and
`digest`, so tampering is detectable). The first record is the run header
(config, dataset digest, plan digest, initial parameter digest, initial probe
loss). Every subsequent record is one step:

```
step, status, batch, participants, excluded,
normalization: {denominator, denominator_kind, update_scale,
                raw_grad_sum_digest, raw_grad_sum_norm, raw_loss_sum,
                mean_grad_digest},
per_sample:   [uid, file, shard, worker, computed, loss, grad_digest | reason],
params_before_digest, params_after_digest, probe_loss, probe_digest
```

`excluded` names **every input of that step that did not participate**, with
`reason` and a `disposition`:

* `dropped_bad_sample` — the corrupt sample itself (`drop_sample`)
* `rolled_back_bad_sample` — the corrupt sample (`rollback_step`)
* `rolled_back_valid_sample` — a healthy peer undone by rollback, with a
  `detail` naming the corrupt uid(s) that caused it

This is what makes "the batch was rolled back because uid 7 was bad" explicit
rather than an implicit skip.

## Steps, checkpoints and restart

After each step the runner (a) appends and fsyncs the step record, then
(b) atomically writes `checkpoint.json` (fsync + rename), then (c) moves on.
The checkpoint holds the next step to run, the parameters and their digest,
the plan/dataset/config digests, the committed `log_seq` and `log_head_digest`,
and the new count of applied / rolled_back / no_update steps.

A crash between (a) and (b) leaves exactly one uncommitted log record. A kill
during the append itself can additionally leave a **torn final line** (half a
JSON object, no newline). `resume` tolerates only that tail case: it drops the
torn fragment, truncates back to the checkpoint's committed `log_seq`, and
reports both counts. Corruption in the *middle* of the log (a bad line followed
by parseable records) is never silently accepted — resume and `inspect` both
fail loudly.

On resume the runner:

1. verifies the checkpoint parameter digest and the plan / dataset / config
   digests (and refuses if any of them changed structurally);
2. truncates the log back to the checkpoint's committed `log_seq` (reporting
   how many records were discarded);
3. replays the step from the checkpointed parameters.

`restart_report.json` states `resumed_at_step`, `uncommitted_log_records_discarded`,
and `prior_inputs_not_participating` plus the full `prior_excluded_ledger` — so
after a restart you can name every input that did not participate before it,
instead of discovering a silent gap. The tests assert that a crash+resume run
ends with the same parameter digest, log length and step counts as an
uninterrupted reference run (for both modes, and with a different worker count).

`summary.json` reconciles everything at the end:

* `steps_total`, `steps_logged`, `steps_applied`, `steps_rolled_back`,
  `steps_no_update`, `checkpoint_step`, `params_digest`, `final_probe_loss`;
* `excluded_ledger` — the deduplicated union of all per-step exclusions;
* `inputs_never_participating` — every dataset uid that never took part in an
  applied update, each flagged `damaged: true/false`. `damaged` is true only if
  the input's own file was reported bad; a healthy input is listed here only
  because every batch containing it was rolled back.

`inspect` fails with exit code 2 if the log seq numbers are non-contiguous, a
record digest is wrong, the checkpoint ledger differs from the union of per-step
`excluded` entries, or the number of logged steps disagrees with the checkpoint.

## Layout

```
mp_train/core.py     tiny MLP, canonical float formatting, digests
mp_train/data.py     dataset generation, checksum-verified reads, corruption
mp_train/runner.py   worker, aggregation/normalization, log, checkpoint, resume
mp_train/cli.py      gen / corrupt / verify-dataset / run / resume / inspect
tests/test_runner.py
```
