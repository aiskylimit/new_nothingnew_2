import gzip, os, shutil, sys
from common import OUT, meta_path

D = os.path.join(os.path.dirname(OUT), "pack")
for d, _, fs in os.walk(OUT):
    for f in fs:
        p = os.path.join(d, f)
        r = os.path.relpath(p, OUT)
        if r.startswith("prompts") or f.endswith(".tmp") or (f.endswith(".jsonl") and not os.path.exists(meta_path(p))):
            continue
        top = "s" if r.startswith("sealed") else "m"
        q = os.path.join(D, top, r.replace("/", "__") + ".gz")
        if os.path.exists(q) and os.path.getmtime(q) >= os.path.getmtime(p):
            continue
        os.makedirs(os.path.dirname(q), exist_ok=True)
        with open(p, "rb") as a, gzip.open(q + ".tmp", "wb", 6) as b:
            shutil.copyfileobj(a, b, 1 << 20)
        os.replace(q + ".tmp", q)
n = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(D) for f in fs)
print(f"pack: {n / 1e6:.1f} MB")
