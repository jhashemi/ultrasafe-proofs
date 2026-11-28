"""Decision receipt with parameter level attribution, and an interventional check.

Builds a small, fully deterministic credit decision model, issues a signed receipt for each
decision that carries the exact weights, the exact input, the per parameter contribution and the
decision, then runs an interventional test: zero the weights the receipt blames and confirm the
logit moves as the receipt predicted. A verifier recomputes everything from the receipt alone.

Run:  python3 decision_receipt.py issue     # trains, issues receipts, writes evidence
      python3 decision_receipt.py verify <receipt.json>
"""
import base64
import hashlib
import json
import os
import sys

import numpy as np

try:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    HAVE_CRYPTO = True
except Exception:
    HAVE_CRYPTO = False

OUT_DIR = "/home/ubuntu/ultrasafe-license/redo/evidence/decision_receipts"
SEED = 20261128
FEATURES = ["income_k", "debt_to_income", "delinquencies_12m", "tenure_years", "utilisation"]


def build_data(n=400):
    rng = np.random.default_rng(SEED)
    income = rng.normal(70, 20, n)
    dti = rng.uniform(0.05, 0.75, n)
    delinq = rng.poisson(0.35, n).astype(float)
    tenure = rng.uniform(0, 20, n)
    util = rng.uniform(0, 1, n)
    X = np.column_stack([income, dti, delinq, tenure, util])
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    w_true = np.array([0.9, -1.4, -1.1, 0.5, -0.8])
    logit = Z @ w_true + 0.15 * rng.normal(size=n)
    y = (logit > 0).astype(float)
    return X, y, mu, sd


def train(X, y, epochs=4000, lr=0.15):
    mu, sd = X.mean(0), X.std(0)
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = p - y
        w -= lr * (Z.T @ g) / len(y)
        b -= lr * g.mean()
    return w, b, mu, sd


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def contributions(z, w):
    return (z * w).tolist()


def issue():
    os.makedirs(OUT_DIR, exist_ok=True)
    X, y, _, _ = build_data()
    w, b, mu, sd = train(X, y)
    acc = float(((1 / (1 + np.exp(-((X - mu) / sd @ w + b))) > 0.5) == (y > 0.5)).mean())

    key = Ed25519PrivateKey.generate() if HAVE_CRYPTO else None
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw) if key else b""

    cases = []
    for i in [3, 17, 42]:
        x = X[i]
        z = (x - mu) / sd
        logit = float(z @ w + b)
        p = 1 / (1 + np.exp(-logit))
        contrib = contributions(z, w)
        order = np.argsort(-np.abs(np.array(contrib)))
        top = int(order[0])
        # interventional test: zero the weight the receipt blames for this decision
        w_pert = w.copy()
        w_pert[top] = 0.0
        logit_pert = float(z @ w_pert + b)
        # what the receipt predicted the ablation would do
        predicted_shift = -contrib[top]
        observed_shift = logit_pert - logit
        tolerance = 1e-12
        receipt_core = {
            "case_index": i,
            "features": FEATURES,
            "input": x.tolist(),
            "weights": w.tolist(),
            "bias": b,
            "mean": mu.tolist(),
            "scale": sd.tolist(),
            "contributions": contrib,
            "logit": logit,
            "probability": p,
            "decision": "decline" if p > 0.5 else "approve",
            "top_parameter": {"feature": FEATURES[top], "weight_index": top, "contribution": contrib[top]},
            "intervention": {
                "action": f"zero weight[{top}] ({FEATURES[top]})",
                "predicted_logit_shift": predicted_shift,
                "observed_logit_shift": observed_shift,
                "abs_error": abs(observed_shift - predicted_shift),
                "tolerance": tolerance,
                "verdict": "PASS" if abs(observed_shift - predicted_shift) <= tolerance else "FAIL",
            },
        }
        payload = {"schema": "ultrasafe-decision-receipt/v1", "core": receipt_core}
        digest = sha(payload)
        env = {"schema": "ultrasafe-decision-receipt-envelope/v1", "payload_sha256": digest}
        if key:
            sig = key.sign(digest.encode())
            env["signature"] = {"alg": "Ed25519", "sig_b64": base64.b64encode(sig).decode(),
                                "public_key_b64": base64.b64encode(pub).decode()}
        path = os.path.join(OUT_DIR, f"decision_{i}.json")
        json.dump({"payload": payload, "envelope": env}, open(path, "w"), indent=1)
        cases.append({"case": i, "decision": receipt_core["decision"], "p": round(p, 4),
                      "top": FEATURES[top], "intervention": receipt_core["intervention"]["verdict"],
                      "file": path})

    summary = {
        "schema": "ultrasafe-decision-receipt-run/v1",
        "model": {"type": "logistic regression, deterministic", "seed": SEED, "train_accuracy": round(acc, 4),
                  "n_train": int(len(y)), "features": FEATURES},
        "cases": cases,
        "verdict": "PASS" if all(c["intervention"] == "PASS" for c in cases) else "FAIL",
        "ran_utc": __import__("time").strftime("%Y-%m-%dT%H:%M:%SZ", __import__("time").gmtime()),
        "signing": "Ed25519 per receipt, public key embedded in each envelope" if key else "unsigned: cryptography not installed",
    }
    json.dump(summary, open(os.path.join(OUT_DIR, "run_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


def verify(path):
    doc = json.load(open(path))
    payload, env = doc["payload"], doc["envelope"]
    digest = sha(payload)
    ok_digest = digest == env["payload_sha256"]
    ok_sig = None
    if "signature" in env:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        pk = Ed25519PublicKey.from_public_bytes(base64.b64decode(env["signature"]["public_key_b64"]))
        try:
            pk.verify(base64.b64decode(env["signature"]["sig_b64"]), digest.encode())
            ok_sig = True
        except Exception:
            ok_sig = False
    core = payload["core"]
    x = np.array(core["input"]); w = np.array(core["weights"]); b = core["bias"]
    mu = np.array(core["mean"]); sd = np.array(core["scale"])
    z = (x - mu) / sd
    logit = float(z @ w + b)
    ok_logit = abs(logit - core["logit"]) < 1e-9
    idx = core["top_parameter"]["weight_index"]
    w2 = w.copy(); w2[idx] = 0.0
    shift = float(z @ w2 + b) - logit
    ok_intervention = abs(shift - core["intervention"]["predicted_logit_shift"]) <= core["intervention"]["tolerance"]
    print(json.dumps({"file": path, "digest_ok": ok_digest, "signature_ok": ok_sig,
                      "logit_recomputes": ok_logit, "intervention_reproduced": ok_intervention,
                      "verdict": "PASS" if all([ok_digest, ok_sig is not False, ok_logit, ok_intervention]) else "FAIL"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(sys.argv[2])
    else:
        issue()
