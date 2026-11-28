import json, hashlib, sys

base = "/home/ubuntu/arc107-receipts-verify/cid_exec/"
h = json.load(open(base + "CHAIN_HEAD_V3.json"))
prev = "0" * 64
ok = True
rows = []
for link in h["links"]:
    name = link["name"]
    r = json.load(open(base + name + ".json"))
    calc = hashlib.sha256(json.dumps({"receipt": r, "hash16": link["hash16"], "prev": prev},
                                     sort_keys=True).encode()).hexdigest()
    match = calc == link["link"]
    ok = ok and match
    rows.append((name, "OK" if match else "MISMATCH", calc[:16]))
    prev = calc

for name, status, h16 in rows:
    print("%-26s %-9s %s" % (name, status, h16))
print("CHAIN_VERIFY:", "PASS" if ok else "FAIL", "| head:", prev[:16], "| head_claimed:", (h.get("chain_head") or h.get("head", ""))[:16],
      "| head_match:", prev == (h.get("chain_head") or h.get("head", "")))
print("receipts_chained:", len(h["links"]))
