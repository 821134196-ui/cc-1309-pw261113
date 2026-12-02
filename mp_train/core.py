"""Tiny deterministic model + canonical numeric helpers.

Architecture: 2 inputs -> 4 tanh hidden -> 1 sigmoid, binary cross-entropy.
Parameter layout (flat list, row-major):
    [ W1 (HIDDEN * FEATURES), b1 (HIDDEN), W2 (HIDDEN), b2 (1) ]

Everything is pure Python so the whole runner is dependency free.  Worker
processes only compute *raw* per-sample gradient sums; the coordinator is
the single place that normalizes.  That is what keeps the two corruption
modes on the same footing (see runner.py).
"""

from __future__ import annotations

import hashlib
import math
import random

FEATURES = 2
HIDDEN = 4

W1_OFF = 0
B1_OFF = FEATURES * HIDDEN
W2_OFF = B1_OFF + HIDDEN
B2_OFF = W2_OFF + HIDDEN
N_PARAMS = B2_OFF + 1


# --------------------------------------------------------------------------
# canonical serialization / digests
# --------------------------------------------------------------------------

def canonical_float(value: float) -> str:
    """A repr that round-trips exactly and normalizes -0.0 to 0.0."""
    v = float(value)
    if v == 0.0:
        v = 0.0
    if math.isnan(v) or math.isinf(v):
        raise ValueError("non-finite value cannot be checkpointed: %r" % (v,))
    return repr(v)


def canonical_values(values) -> str:
    return "[" + ",".join(canonical_float(v) for v in values) + "]"


def digest_values(values) -> str:
    payload = canonical_values(values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def digest_json(obj) -> str:
    import json

    payload = json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------
# model
# --------------------------------------------------------------------------

def init_params(seed: int) -> list:
    """Deterministic initialization (independent of hashing / process state)."""
    rng = random.Random(int(seed))
    values = []
    # W1: uniform(-1, 1)
    for _ in range(FEATURES * HIDDEN):
        values.append(rng.uniform(-1.0, 1.0))
    # b1: uniform(-0.5, 0.5)
    for _ in range(HIDDEN):
        values.append(rng.uniform(-0.5, 0.5))
    # W2: uniform(-0.5, 0.5)
    for _ in range(HIDDEN):
        values.append(rng.uniform(-0.5, 0.5))
    # b2
    values.append(0.0)
    assert len(values) == N_PARAMS
    return values


def _sigmoid(z: float) -> float:
    # Numerically stable form.
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def forward(params, x0: float, x1: float):
    """Return (probability, hidden activations, logit)."""
    w1 = params[W1_OFF:B1_OFF]
    b1 = params[B1_OFF:W2_OFF]
    w2 = params[W2_OFF:B2_OFF]
    b2 = params[B2_OFF]

    hidden = []
    for j in range(HIDDEN):
        pre = b1[j] + w1[j * FEATURES] * x0 + w1[j * FEATURES + 1] * x1
        hidden.append(math.tanh(pre))
    z = b2
    for j in range(HIDDEN):
        z += w2[j] * hidden[j]
    return _sigmoid(z), hidden, z


def bce_loss(probability: float, y: int) -> float:
    eps = 1e-12
    p = min(max(probability, eps), 1.0 - eps)
    if y == 1:
        return -math.log(p)
    return -math.log(1.0 - p)


def sample_grad_loss(params, x0: float, x1: float, y: int):
    """Return (flat gradient of the sample's BCE loss, loss value)."""
    p, hidden, _z = forward(params, x0, x1)
    loss = bce_loss(p, y)
    dz = p - y

    grad = [0.0] * N_PARAMS
    # b2 and W2
    grad[B2_OFF] = dz
    for j in range(HIDDEN):
        grad[W2_OFF + j] = dz * hidden[j]
    # hidden pre-activations
    for j in range(HIDDEN):
        d_pre = dz * params[W2_OFF + j] * (1.0 - hidden[j] * hidden[j])
        grad[B1_OFF + j] = d_pre
        grad[j * FEATURES] = d_pre * x0
        grad[j * FEATURES + 1] = d_pre * x1
    return grad, loss
