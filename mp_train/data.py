"""Damage a sample on disk (deterministic) and return the reader's real verdict."""

from __future__ import annotations

import hashlib
import json
import os

from . import core


def _label(x0: int, x1: int) -> int:
    return int(x0) ^ int(x1)


_CANON = dict(sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _payload(uid: int, x0: float, x1: float, y: int) -> dict:
    return {"uid": int(uid), "x": [float(x0), float(x1)], "y": int(y)}


def _checksum(payload: dict) -> str:
    raw = json.dumps(payload, **_CANON).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def sample_filename(uid: int) -> str:
    return "samples/%05d.sample.json" % int(uid)


def generate_dataset(root: str, count: int = 64, seed: int = 7) -> dict:
    os.makedirs(os.path.join(root, "samples"), exist_ok=True)
    combos = [(0, 0), (0, 1), (1, 0), (1, 1)]
    entries = []
    for uid in range(int(count)):
        x0, x1 = combos[uid % 4]
        payload = _payload(uid, x0, x1, _label(x0, x1))
        record = dict(payload, checksum=_checksum(payload))
        path = sample_filename(uid)
        with open(os.path.join(root, path), "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1, sort_keys=True)
            fh.write("\n")
        entries.append({"uid": uid, "file": path})
    manifest = {"task": "xor", "seed": int(seed), "count": len(entries),
                "samples": entries}
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return manifest


def load_manifest(root: str) -> dict:
    path = os.path.join(root, "manifest.json")
    with open(path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("task") != "xor":
        raise ValueError("unsupported task in %s: %r" % (path, manifest.get("task")))
    seen = set()
    for entry in manifest["samples"]:
        uid = entry["uid"]
        if not isinstance(uid, int) or uid < 0:
            raise ValueError("bad uid in manifest: %r" % (uid,))
        if uid in seen:
            raise ValueError("duplicate uid in manifest: %r" % (uid,))
        seen.add(uid)
        if not isinstance(entry.get("file"), str):
            raise ValueError("bad file entry for uid %r" % (uid,))
    return manifest


def manifest_fingerprint(manifest: dict) -> str:
    return core.digest_json({"task": manifest["task"], "count": manifest["count"],
                             "samples": manifest["samples"]})


def read_sample(root: str, entry: dict):
    """Read + verify one sample.

    Returns (payload, None) on success, or (None, bad_report) with keys
    uid/file/reason/detail where reason is one of
    missing | unreadable | invalid_payload | checksum_mismatch.
    """
    uid = entry["uid"]
    rel = entry["file"]
    base = {"uid": uid, "file": rel}
    path = os.path.join(root, rel)
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return None, dict(base, reason="missing", detail="file does not exist")
    except OSError as exc:
        return None, dict(base, reason="unreadable",
                          detail="%s: %s" % (type(exc).__name__, exc))
    try:
        record = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, dict(base, reason="unreadable",
                          detail="%s: %s" % (type(exc).__name__, exc))
    if not isinstance(record, dict):
        return None, dict(base, reason="invalid_payload",
                          detail="top-level value is not an object")
    for key in ("uid", "x", "y", "checksum"):
        if key not in record:
            return None, dict(base, reason="invalid_payload",
                              detail="missing field %r" % (key,))
    if record["uid"] != uid:
        return None, dict(base, reason="invalid_payload",
                          detail="uid field %r does not match manifest"
                          % (record["uid"],))
    x = record["x"]
    if (not isinstance(x, list) or len(x) != core.FEATURES
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                       for v in x)):
        return None, dict(base, reason="invalid_payload",
                          detail="x must be a list of %d numbers" % core.FEATURES)
    if record["y"] not in (0, 1) or isinstance(record["y"], bool):
        return None, dict(base, reason="invalid_payload",
                          detail="y must be 0 or 1")
    payload = _payload(record["uid"], float(x[0]), float(x[1]), int(record["y"]))
    if record["checksum"] != _checksum(payload):
        return None, dict(base, reason="checksum_mismatch",
                          detail="stored checksum %s != computed %s"
                          % (record["checksum"], _checksum(payload)))
    return payload, None


CORRUPTION_KINDS = ("missing", "truncate", "garbage", "payload", "bitflip")


def corrupt(root: str, uid: int, how: str) -> dict:
    """Damage sample `uid`; return the report `read_sample` actually produces."""
    manifest = load_manifest(root)
    by_uid = {e["uid"]: e for e in manifest["samples"]}
    if uid not in by_uid:
        raise KeyError("uid %r not in dataset" % (uid,))
    entry = by_uid[uid]
    path = os.path.join(root, entry["file"])
    if how == "missing":
        os.unlink(path)
    elif how == "truncate":
        with open(path, "rb") as fh:
            raw = fh.read()
        with open(path, "wb") as fh:
            fh.write(raw[: max(1, len(raw) // 2)])
    elif how == "garbage":
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("not a sample at all\n")
    elif how == "payload":
        with open(path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
        record["x"][0] = 1.0 - float(record["x"][0])   # leave checksum stale
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, indent=1, sort_keys=True)
            fh.write("\n")
    elif how == "bitflip":
        with open(path, "rb") as fh:
            raw = fh.read()
        # Flip one bit inside a digit and one bit inside the checksum hex so
        # that either JSON breaks (unreadable) or the checksum mismatches.
        idx = raw.find(b'"x": [')
        digit = raw.find(b"0", idx) if idx != -1 else -1
        if digit == -1:
            digit = raw.find(b"0")
        digit = max(0, digit)
        raw = bytearray(raw)
        raw[digit] ^= 0x01
        checksum = raw.find(b'"checksum": "')
        if checksum != -1:
            pos = checksum + len(b'"checksum": "')
            raw[pos] ^= 0x01
        with open(path, "wb") as fh:
            fh.write(bytes(raw))
    else:
        raise ValueError("unknown corruption mode %r (choose from %r)"
                         % (how, CORRUPTION_KINDS))
    payload, bad = read_sample(root, entry)
    if bad is None:
        raise RuntimeError(
            "corruption %r on uid %r left the sample valid; dataset layout "
            "unexpected" % (how, uid))
    bad["how"] = how
    return bad


def verify_dataset(root: str) -> dict:
    manifest = load_manifest(root)
    good, bad = [], []
    for entry in manifest["samples"]:
        _payload_or_none, report = read_sample(root, entry)
        (bad if report is not None else good).append(
            report if report is not None else entry["uid"])
    return {"good": good, "bad": bad}
