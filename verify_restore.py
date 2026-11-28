"""Restore replay: verify a private safetensors checkpoint against its signed tensor manifest.

Streams the file once from Hugging Face, recomputes the header digest, the whole-file digest and
the per-tensor digests recorded in the manifest, and writes a receipt. Nothing is stored on disk.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

REPO = "jhashemi/fwsp-models"
PATH = "qwen38fn/20260927-fixed/model.safetensors"
MANIFEST = "/tmp/hfm/manifest.json"
OUT = "/home/ubuntu/ultrasafe-license/redo/evidence/restore_replay_receipt.json"
TOKEN = os.environ.get("HF_TOKEN", "")

CHUNK = 8 * 1024 * 1024


def resolve_url():
    return f"https://huggingface.co/{REPO}/resolve/main/{PATH}"


def main():
    man = json.load(open(MANIFEST))
    tensors = man["tensors"]
    order = sorted(tensors.items(), key=lambda kv: kv[1]["data_offsets"][0])
    want_checkpoint = man["checkpoint_sha256"]
    want_header = man["header_sha256"]
    hdr_len = man["header_len"]

    req = urllib.request.Request(resolve_url(), headers={"Authorization": f"Bearer {TOKEN}"})
    started = time.time()
    whole = hashlib.sha256()
    mismatches = []
    checked = 0
    total_bytes = 0

    with urllib.request.urlopen(req, timeout=120) as r:
        # the manifest records the data region only, so read the on-disk header first
        n = int.from_bytes(r.read(8), "little")
        hdr = r.read(n)
        whole.update(n.to_bytes(8, "little"))
        whole.update(hdr)
        hdr_ok = hashlib.sha256(hdr).hexdigest() == want_header
        # data region begins here
        idx = 0
        buf = b""
        pos = 0

        def take(count):
            """yield exactly count bytes from the stream"""
            nonlocal buf, pos
            while count > 0:
                if not buf:
                    buf = r.read(min(CHUNK, count))
                    if not buf:
                        raise EOFError("stream ended early")
                n_take = min(len(buf), count)
                piece, buf = buf[:n_take], buf[n_take:]
                pos += n_take
                count -= n_take
                yield piece

        for name, meta in order:
            start, end = meta["data_offsets"]
            if start > pos:
                # skip any gap (should not exist)
                for piece in take(start - pos):
                    whole.update(piece)
            h = hashlib.sha256()
            need = end - start
            for piece in take(need):
                h.update(piece)
                whole.update(piece)
            total_bytes += need
            checked += 1
            if h.hexdigest() != meta["sha256"]:
                mismatches.append(name)
            if checked % 200 == 0:
                print(f"[{checked}/{len(order)}] {name} ok={not mismatches}", flush=True)

    whole_ok = whole.hexdigest() == want_checkpoint
    elapsed = round(time.time() - started, 1)
    receipt = {
        "schema": "ultrasafe-restore-replay/v1",
        "repo": REPO,
        "path": PATH,
        "manifest_sha256": hashlib.sha256(open(MANIFEST, "rb").read()).hexdigest(),
        "checkpoint_sha256_expected": want_checkpoint,
        "checkpoint_sha256_observed": whole.hexdigest(),
        "checkpoint_match": whole_ok,
        "header_sha256_match": hdr_ok,
        "tensors_checked": checked,
        "tensors_expected": len(order),
        "tensor_mismatches": mismatches[:20],
        "bytes_hashed": total_bytes,
        "elapsed_s": elapsed,
        "verdict": "PASS" if (whole_ok and hdr_ok and not mismatches and checked == len(order)) else "FAIL",
        "ran_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(receipt, open(OUT, "w"), indent=1)
    print(json.dumps(receipt, indent=1))
    print("RESTORE REPLAY", receipt["verdict"], "blocks", checked, "matches", checked - len(mismatches),
          "mismatches", len(mismatches), "bytes", total_bytes, "seconds", elapsed)


if __name__ == "__main__":
    main()
