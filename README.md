# UltraSafe proofs

Four checks that a third party can run without trusting us. Each script prints the verdict it
reached and exits non zero on failure. Nothing here needs a database, a service, or our
cooperation beyond a read token for the private model store.

## 1. Restore replay

`verify_restore.py` streams the fixed 7B export from the private model store, recomputes the
header digest, the whole checkpoint digest, and the digest of every tensor, and compares each
against the signed tensor manifest. It stores nothing on disk.

```
export HF_TOKEN=<read token>
python3 verify_restore.py
RESTORE REPLAY PASS blocks 1157 matches 1157 mismatches 0 bytes 14424938240
```

Receipt: `evidence/restore_replay_receipt.json`. Pinned checkpoint digest
`07ec8c101796056cacd4ca5019ba25d5254bae01de3e5021c28d53b5dcd3285a`.

## 2. Decision receipt with parameter level attribution

`decision_receipt.py issue` trains a deterministic credit decision model, issues three signed
receipts, and runs an interventional test on each: zero the weight the receipt blames, confirm
the logit moves exactly as the receipt predicted.

`decision_receipt.py verify <receipt>` recomputes the signature, the digest, the logit and the
intervention from the receipt alone.

```
python3 decision_receipt.py verify evidence/decision_receipts/decision_17.json
"digest_ok": true, "signature_ok": true
"logit_recomputes": true, "intervention_reproduced": true
"verdict": "PASS"
```

Scope: a small deterministic model. It proves the receipt format and the interventional check,
not attribution at frontier scale.

## 3. Deletion certificate

`deletion_certificate.py verify <envelope>` checks the manifest digest over every file, the
signed payload, and the signing key against one another. It proves what existed and that it is
absent. It does not claim a forensic wipe of the medium.

```
python3 deletion_certificate.py verify evidence/deletion_cert/envelope.json
"verify": "PASS", "payload_sha256_matches_envelope": true
"ed25519_signature_valid": true, "key_id_matches_public_key": true
```

## 4. Run bundle chain audit

`chain_audit.py` recomputes every link of a run bundle journal from the receipt bytes and the
previous link, then compares the recomputed head with the recorded head.

```
python3 chain_audit.py
CHAIN_VERIFY: PASS | head_match: True | receipts_chained: 7
```

## What is not here

Bit identical erasure at 7B scale. Adapter scale is proven separately. Attribution inside a
customer's production model is the empirical question the compatibility assessment buys.
