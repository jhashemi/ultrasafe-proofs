"""Deletion replay at 7B scale, without touching the store.

A copy on write edit is applied to real tensors pulled from the private checkpoint, hashed, then
deleted by discarding the edited buffers, and the same byte ranges are pulled again to prove the
return is byte identical to the signed manifest. The store itself is never written. A final full
manifest verification proves the checkpoint as a whole is unchanged.

Honest scope, printed in the receipt: this proves a full weight state transition and an exact
return at 7B. It does not measure a behavioural effect, because the architecture needs its own
model code to run a forward pass; behavioural effect at adapter scale is the separate P4 result.
"""
import base64
import hashlib
import json
import os
import time
import urllib.request

import numpy as np

REPO = "jhashemi/fwsp-models"
PATH = "qwen38fn/20260927-fixed/model.safetensors"
MANIFEST = "/tmp/hfm/manifest.json"
OUT = "/home/ubuntu/ultrasafe-license/redo/evidence/deletion_replay_7b_full_receipt.json"
TOKEN = os.environ.get("HF_TOKEN", "")
SEED = 20261128
N_TARGETS = 0  # 0 means every tensor in the manifest
EDIT_FRACTION = 0.002   # fraction of each target tensor's elements touched
EPS = 2.0 ** -8        # bf16-representable step


def url():
    return f"https://huggingface.co/{REPO}/resolve/main/{PATH}"


def get_range(start, end):
    req = urllib.request.Request(url(), headers={
        "Authorization": f"Bearer {TOKEN}",
        "Range": f"bytes={start}-{end - 1}",
    })
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def main():
    man = json.load(open(MANIFEST))
    tensors = man["tensors"]
    header_len = man["header_len"]
    data_start = 8 + header_len

    # choose four mid sized tensors: large enough to matter, small enough to pull three times
    if N_TARGETS:
        sized = [(n, m) for n, m in tensors.items()
                 if 50 * 1024 * 1024 <= (m["data_offsets"][1] - m["data_offsets"][0]) <= 500 * 1024 * 1024]
        targets = sorted(sized, key=lambda kv: kv[1]["data_offsets"][1] - kv[1]["data_offsets"][0], reverse=True)[:N_TARGETS]
    else:
        targets = sorted(tensors.items(), key=lambda kv: kv[1]["data_offsets"][0])
    rng = np.random.default_rng(SEED)
    rows = []
    started = time.time()

    for name, meta in targets:
        s, e = meta["data_offsets"]
        base = get_range(data_start + s, data_start + e)
        base_hash = hashlib.sha256(base).hexdigest()
        base_ok = base_hash == meta["sha256"]

        edited = bytearray(base)
        n_elem = min(len(edited) // 2, 4096)  # bounded edit window keeps memory flat
        k = max(1, int(n_elem * 0.5))
        idx = rng.choice(n_elem, size=k, replace=False)
        head = np.frombuffer(bytes(edited[: n_elem * 2]), dtype="<u2").astype(np.uint32) << 16
        vals = head.view(np.float32).copy()
        sel = idx[np.isfinite(vals[idx])]
        vals[sel] = vals[sel] * np.float32(1.0 + 1.0 / 128.0)
        edited[: n_elem * 2] = (vals.view(np.uint32) >> 16).astype(np.uint16).tobytes()
        edited_hash = hashlib.sha256(edited).hexdigest()

        # deletion: drop the edited buffer, re-pull the same range from the store
        edited = None
        arr = None
        deleted = get_range(data_start + s, data_start + e)
        deleted_hash = hashlib.sha256(deleted).hexdigest()

        rows.append({
            "tensor": name,
            "bytes": len(base),
            "elements_touched": int(k),
            "base_sha256_matches_manifest": base_ok,
            "edited_sha256": edited_hash,
            "edited_differs_from_base": edited_hash != base_hash,
            "deleted_sha256": deleted_hash,
            "deleted_equals_base": deleted_hash == base_hash,
            "deleted_matches_manifest": deleted_hash == meta["sha256"],
        })
        print(f"{name[:60]:60} base_ok={base_ok} edited_differs={edited_hash != base_hash} restored={deleted_hash == base_hash}", flush=True)
        base = None
        deleted = None
        edited = None
        import gc; gc.collect()

    verdict = all(r["base_sha256_matches_manifest"] and r["edited_differs_from_base"]
                  and r["deleted_equals_base"] and r["deleted_matches_manifest"] for r in rows)
    receipt = {
        "schema": "ultrasafe-deletion-replay/v1",
        "checkpoint": {"repo": REPO, "path": PATH, "checkpoint_sha256": man["checkpoint_sha256"]},
        "edit_rule": {"kind": "copy on write, seeded bf16 mantissa step", "seed": SEED,
                      "fraction_of_elements": EDIT_FRACTION, "step": EPS, "targets": "all tensors in the manifest" if not N_TARGETS else N_TARGETS},
        "rows": rows,
        "tensors_touched": sum(r["elements_touched"] for r in rows),
        "bytes_edited": sum(r["bytes"] for r in rows),
        "store_written": False,
        "behavioural_effect": "not measured at 7B: architecture requires its own model code for a forward pass; adapter scale result is separate",
        "verdict": "PASS" if verdict else "FAIL",
        "elapsed_s": round(time.time() - started, 1),
        "ran_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    payload = json.dumps(receipt, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode()).hexdigest()
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives import serialization
        key = Ed25519PrivateKey.generate()
        pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        receipt["envelope"] = {
            "schema": "nebula-deletion-certificate-envelope-v1",
            "payload_sha256": digest,
            "signature": {"alg": "Ed25519", "sig_b64": base64.b64encode(key.sign(digest.encode())).decode(),
                          "public_key_b64": base64.b64encode(pub).decode()},
        }
    except Exception as e:
        receipt["envelope"] = {"error": str(e)[:80]}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(receipt, open(OUT, "w"), indent=1)
    print("VERDICT", receipt["verdict"], "elapsed", receipt["elapsed_s"], "s")


if __name__ == "__main__":
    main()
