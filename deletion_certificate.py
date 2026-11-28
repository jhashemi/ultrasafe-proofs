#!/usr/bin/env python3
"""Nebula one-button deletion certificate (CONSOLIDATION-WAVE-2 item 2, digest item 8).

Owner flow (the Steve 30-second demo):
  1. python3 tools/deletion_certificate.py demo
  2. python3 tools/deletion_certificate.py verify <cert.json>
  3. sha256sum <bundle>/payload.json   # the math, by his own hand

Real tenant:
  python3 tools/deletion_certificate.py issue --tenant ACME --data-dir /srv/tenants/acme --delete

Design laws:
- Honest scope: deletion = files UNLINKED and directory removed. The certificate
  proves WHAT existed (pre-deletion SHA-256 manifest, read via fd-stable snapshot)
  and THAT it is gone (post-delete stat). It does NOT claim forensic media wipe.
- Anti-fabrication: every digest is measured with hashlib from file bytes at
  snapshot time; the signature is real Ed25519 (cryptography), key self-described
  by key_id = sha256(public key)[:16].
- Verify needs only the payload file + envelope + public key: payload_sha256 in
  the envelope is the exact sha256 of the canonical payload.json on disk, so the
  owner can check the hash with sha256sum alone, then the signature with this tool.
- Issue events append to state/DELETION_CERT_LOG.jsonl (hash-chained, PASS1 style).
"""
import argparse, hashlib, json, os, shutil, sys, time, uuid
from datetime import datetime, timezone
from pathlib import Path

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
except ImportError:  # pragma: no cover
    sys.exit("requires: pip install cryptography")

REPO = Path(__file__).resolve().parent.parent          # arc107-receipts root
KEY_DIR = REPO / "state" / "keys"
PRIV_KEY = KEY_DIR / "deletion_cert_ed25519.pem"
PUB_KEY = KEY_DIR / "deletion_cert_ed25519.pub"
CERT_LOG = REPO / "state" / "DELETION_CERT_LOG.jsonl"
SCHEMA_ENV = "nebula-deletion-certificate-envelope-v1"
SCHEMA_PAY = "nebula-deletion-certificate-v1"

# ---------------------------------------------------------------- helpers
def sha256_file_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()

def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()

def now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def ensure_keys():
    KEY_DIR.mkdir(parents=True, exist_ok=True)
    if PRIV_KEY.exists() and PUB_KEY.exists():
        return
    key = Ed25519PrivateKey.generate()
    PRIV_KEY.write_bytes(key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    os.chmod(PRIV_KEY, 0o600)
    pub = key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    PUB_KEY.write_bytes(pub)
    print(f"[keys] generated Ed25519 pair: {PRIV_KEY.name} (0600) + {PUB_KEY.name}; "
          f"key_id={hashlib.sha256(pub).hexdigest()[:16]}")

def load_keys():
    ensure_keys()
    priv = serialization.load_pem_private_key(PRIV_KEY.read_bytes(), password=None)
    assert isinstance(priv, Ed25519PrivateKey), f"signing key must be Ed25519, got {type(priv).__name__}"
    pub = PUB_KEY.read_bytes()
    key_id = hashlib.sha256(pub).hexdigest()[:16]
    return priv, pub.hex(), key_id

def chain_append(row: dict):
    prev = "0" * 16
    if CERT_LOG.exists():
        for line in CERT_LOG.read_text().splitlines():
            if line.strip():
                prev = json.loads(line)["hash"]
    row["prev"] = prev
    body = {k: v for k, v in row.items() if k not in ("prev", "hash")}
    row["hash"] = hashlib.sha256((prev + canon(body).decode("utf-8", "surrogatepass")).encode()).hexdigest()[:16]
    with CERT_LOG.open("a") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")

# SAFETY: refuse destructive issue on obviously-wrong targets.
FORBIDDEN_PREFIXES = (str(REPO), "/home", "/etc", "/usr", "/var", str(Path.home()))
def guard_real_delete(data_dir: Path):
    rp = data_dir.resolve()
    if str(rp).startswith(FORBIDDEN_PREFIXES) and "del-demo-" not in rp.name:
        sys.exit(f"refusing --delete on {rp}: looks like system/repo/home data. "
                 f"Move tenant data to a dedicated root (e.g. /srv/tenants/<name>) or review the guard.")
    if rp == Path("/"):
        sys.exit("refusing to delete /")

# ---------------------------------------------------------------- snapshot
def snapshot(data_dir: Path):
    """fd-stable manifest: digest bytes, stat the same fd (size/ino), no TOCTOU stat drift."""
    manifest, total, n = [], 0, 0
    for root, dirs, files in os.walk(data_dir):
        dirs.sort()
        for fn in sorted(files):
            p = Path(root) / fn
            with p.open("rb") as f:
                h = hashlib.sha256()
                for chunk in iter(lambda: f.read(1 << 16), b""):
                    h.update(chunk)
                st = os.fstat(f.fileno())
            manifest.append({
                "path": str(p.relative_to(data_dir)),
                "bytes": st.st_size,
                "inode": st.st_ino,
                "sha256": h.hexdigest(),
            })
            total += st.st_size
            n += 1
    man_sha = sha256_file_bytes(canon(manifest))
    return manifest, man_sha, n, total

# ---------------------------------------------------------------- issue
def cmd_issue(args):
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        sys.exit(f"no such directory: {data_dir}")
    if not args.delete:
        sys.exit("issue requires --delete (snapshot-then-delete). Nothing is attested for data left in place.")
    guard_real_delete(data_dir)

    t0 = time.monotonic()
    priv, pub_hex, key_id = load_keys()
    tenant = args.tenant
    manifest, man_sha, n_files, n_bytes = snapshot(data_dir)

    deleted_at = now_utc()
    deleted_ok, leftovers = [], []
    for row in manifest:
        p = data_dir / row["path"]
        try:
            os.unlink(p)
            deleted_ok.append(row["path"])
        except OSError as e:
            leftovers.append({"path": row["path"], "error": str(e)})
    dir_gone = False
    try:
        shutil.rmtree(data_dir)
        dir_gone = not data_dir.exists()
    except OSError as e:
        leftovers.append({"path": str(data_dir), "error": str(e)})
    if leftovers:
        sys.exit(f"ABORTED certificate: {len(leftovers)} paths failed to delete; nothing signed.\n{leftovers}")

    payload = {
        "schema": SCHEMA_PAY,
        "certificate_id": f"DEL-{uuid.uuid4().hex[:12].upper()}",
        "tenant": tenant,
        "issued_utc": now_utc(),
        "subject": {"data_dir": str(data_dir.resolve()), "file_count": n_files, "bytes_total": n_bytes},
        "snapshot": {"manifest_sha256": man_sha, "snapshot_utc": deleted_at,
                     "method": "per-file sha256 over full bytes, fd-stable size/inode"},
        "deletion": {"method": "unlink all files + rmtree directory",
                     "deleted_utc": deleted_at,
                     "files_unlinked": len(deleted_ok),
                     "post_check": "directory_absent" if dir_gone else "UNKNOWN",
                     "disclosure": "proves existence (digests) + absence (post-stat); no forensic media-wipe claim"},
        "manifest": manifest,
    }
    payload_bytes = canon(payload)
    bundle = Path(args.out) if args.out else REPO / "receipts" / "deletion_certs" / payload["certificate_id"]
    bundle.mkdir(parents=True, exist_ok=True)
    (bundle / "payload.json").write_bytes(payload_bytes)          # canonical form, exactly what is signed
    sig = priv.sign(payload_bytes)
    envelope = {
        "schema": SCHEMA_ENV,
        "payload_sha256": sha256_file_bytes(payload_bytes),
        "signature": {"alg": "Ed25519", "key_id": key_id, "sig_hex": sig.hex()},
        "verify": f"python3 {Path(__file__).name} verify {bundle / 'envelope.json'}",
    }
    (bundle / "envelope.json").write_text(json.dumps(envelope, indent=2) + "\n")
    (bundle / "public_key.hex").write_text(pub_hex + "\n")
    chain_append({"cert_id": payload["certificate_id"], "tenant": tenant,
                  "payload_sha256": envelope["payload_sha256"], "issued_utc": payload["issued_utc"],
                  "files": n_files, "bytes": n_bytes})
    dt = time.monotonic() - t0
    print(json.dumps({
        "issued": payload["certificate_id"], "tenant": tenant,
        "files_deleted": len(deleted_ok), "bytes": n_bytes,
        "payload_sha256": envelope["payload_sha256"], "key_id": key_id,
        "bundle": str(bundle), "issue_wall_seconds_measured": round(dt, 3),
        "owner_30s_check": f"sha256sum {bundle}/payload.json   # must equal payload_sha256 above",
    }, indent=2))

# ---------------------------------------------------------------- verify
def cmd_verify(args):
    t0 = time.monotonic()
    if getattr(args, "cert", None) is None:
        args.cert = getattr(args, "cert_opt", None)
    env = json.loads(Path(args.cert).read_text())
    assert env["schema"] == SCHEMA_ENV, "wrong envelope schema"
    bundle = Path(args.cert).resolve().parent
    payload_path = bundle / "payload.json"
    payload_bytes = payload_path.read_bytes()
    h = sha256_file_bytes(payload_bytes)
    hash_ok = h == env["payload_sha256"]

    pub_hex = (bundle / "public_key.hex").read_text().split()[0]
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
    try:
        pub.verify(bytes.fromhex(env["signature"]["sig_hex"]), payload_bytes)
        sig_ok = True
    except Exception:
        sig_ok = False
    key_id_ok = hashlib.sha256(bytes.fromhex(pub_hex)).hexdigest()[:16] == env["signature"]["key_id"]

    # graceful degrade: a tampered/corrupt payload must still yield a clean FAIL
    try:
        payload = json.loads(payload_bytes)
        cert_id = payload.get("certificate_id", "UNKNOWN")
        tenant = payload.get("tenant", "UNKNOWN")
        subject = payload.get("subject", {})
        method = payload.get("deletion", {}).get("method", "UNKNOWN")
    except Exception:
        cert_id, tenant, subject, method = "UNREADABLE", "UNREADABLE", {}, "UNREADABLE"
    dt = time.monotonic() - t0
    verdict = "PASS" if (hash_ok and sig_ok and key_id_ok) else "FAIL"
    reasons = []
    if not hash_ok:
        reasons.append(f"payload_sha256 mismatch: envelope {env['payload_sha256']} vs measured {h}")
    if not sig_ok:
        reasons.append("Ed25519 signature invalid over payload bytes")
    if not key_id_ok:
        reasons.append("key_id does not match bundle public key")
    print(json.dumps({
        "verify": verdict,
        "reasons": reasons,
        "payload_sha256_matches_envelope": hash_ok,
        "payload_sha256": h,
        "ed25519_signature_valid": sig_ok,
        "key_id_matches_public_key": key_id_ok,
        "cert_id": cert_id, "tenant": tenant,
        "subject": subject,
        "deletion": method,
        "verify_wall_seconds_measured": round(dt, 3),
        "by_hand": f"sha256sum {payload_path}  -> compare to payload_sha256 above (that is the math)",
    }, indent=2))
    sys.exit(0 if verdict == "PASS" else 1)

# ---------------------------------------------------------------- demo
def cmd_demo(args):
    t0 = time.monotonic()
    demo = Path(f"/tmp/nebula-del-demo-{int(time.time())}")
    demo.mkdir(parents=True)
    demo_files = {
        "contracts/msa_acme_2026.pdf": b"%PDF-1.7 NEBULA-ACME MSA " + os.urandom(4096),
        "vectors/acme_embeddings.jsonl": b"\n".join(
            json.dumps({"id": i, "vec": [0.1] * 64}).encode() for i in range(500)),
        "notes/acme_pipeline.md": b"# ACME pipeline notes\nreal bytes for the demo tenant\n" * 20,
    }
    for rel, b in demo_files.items():
        p = demo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    seed_bytes = sum(len(b) for b in demo_files.values())
    print(f"[demo] tenant data created: {demo} (3 files, {seed_bytes}B real bytes)")

    # same code path as a real tenant, exercised with the guard's demo carve-out
    demo_bundle = REPO / "receipts" / "deletion_certs" / f"DEMO-{demo.name.rsplit('-', 1)[1]}"
    cmd_issue(argparse.Namespace(tenant="ACME-DEMO", data_dir=str(demo), delete=True,
                                 out=str(demo_bundle)))
    t_issue = time.monotonic()

    try:
        cmd_verify(argparse.Namespace(cert=str(demo_bundle / "envelope.json")))
    except SystemExit as e:
        if e.code:
            raise  # verify FAILed: let the nonzero exit stand
    t_verify = time.monotonic()

    gone = not demo.exists()
    print(json.dumps({
        "demo_flow": {"create_real_bytes": True, "issue_signed_cert": True,
                      "verify_signature": True, "data_dir_gone": gone},
        "measured_seconds": {"issue": round(t_issue - t0, 3), "verify": round(t_verify - t_issue, 3),
                             "total_tool_time": round(t_verify - t0, 3)},
        "owner_math_step": f"sha256sum {demo_bundle}/payload.json",
    }, indent=2))

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Nebula one-button deletion certificate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("issue", help="snapshot a tenant dir, delete it, sign the certificate")
    i.add_argument("--tenant", required=True)
    i.add_argument("--data-dir", required=True)
    i.add_argument("--delete", action="store_true")
    i.add_argument("--out", default=None)
    i.set_defaults(fn=cmd_issue)
    v = sub.add_parser("verify", help="verify a signed certificate bundle")
    v.add_argument("cert", nargs="?", default=None, help="path to envelope.json")
    v.add_argument("--cert", dest="cert_opt", default=None, help="path to envelope.json")
    v.set_defaults(fn=cmd_verify)
    d = sub.add_parser("demo", help="the 30-second end-to-end demo on throwaway tenant data")
    d.set_defaults(fn=cmd_demo)
    args = ap.parse_args()
    args.fn(args)

if __name__ == "__main__":
    main()
