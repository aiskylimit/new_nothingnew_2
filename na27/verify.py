import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from common import BASE, PROTOQA_FILES, sha_file

SHA = {
    "models/ouro26/model.safetensors": "2fdf9805a3510b7dc82959a2db4872ef767a5bdc55520c6a1b54fc3e463c1bba",
    "models/ouro14/model.safetensors": "58872a72616c736595b8b7662079c5b12c5a162ec16eae94f21c348dfa9885af",
    "models/judge/consolidated.safetensors": "d446ca97599fa9d98b2e3744d8b83019837a2fe34a80f4353120b1e9b6249b1e",
    "models/judge/tekken.json": "c604f35d1035f534519622c0ec83fed6184978d4fdee92a5bd2a50bc05438094",
    "data/novelty-bench/curated-00000-of-00001.parquet": "f865ba9c31d63e08fe6ca5ec957ee60f4365d0a23bfc9122bfe45fb015ce8291",
    "data/novelty-bench/wildchat-00000-of-00001.parquet": "dbab9ef01471b14094618f93dfc1c6e8283aaaf95d32580754371926c4aadd26",
    "data/infinite-chats-eval/train-00000-of-00001.parquet": "eec7277fc1019dce018b1f9c65f4780bd6cbded2bcce610ca15a74e609ead6b7",
    "data/oasst2/train-00000-of-00001-88ba0162028a73fc.parquet": "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1",
    "data/oasst2/validation-00000-of-00001-1deeef95c3248fe0.parquet": "fd46c63babc0756909a957ee40975bcf5610d58c5d1ab5ff2c57c0f57be1f273",
    "data/entityq/dataset.zip": "015eb64a12fa2f9b2f95d2c78bba69779e0d200dbbd4b0772f3ce57bc00da9c5",
}
SHA.update({f"data/protoqa/{k}": v for k, v in PROTOQA_FILES.items()})
SIZE = {"data/popqa/test.tsv": 5205200, "models/judge/params.json": 807, "models/ouro26/tokenizer.json": 3522644,
        "models/ouro14/tokenizer.json": 3522644, "models/ouro26/config.json": 2000, "models/ouro14/config.json": 1472}


def link(r):
    p = os.path.join(BASE, r)
    if os.path.exists(p):
        return
    c = [f for f in glob.glob(os.path.join(BASE, "x", "**", os.path.basename(r)), recursive=True) if os.path.isfile(f)]
    if len(c) == 1:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        os.symlink(c[0], p)


def check(r):
    p = os.path.join(BASE, r)
    if not os.path.exists(p):
        return r, "missing"
    st = os.stat(p)
    if r in SIZE:
        return r, "ok" if st.st_size == SIZE[r] else f"size {st.st_size}"
    mark = os.path.join(BASE, "verified", r.replace("/", "__") + ".json")
    key = [st.st_size, st.st_mtime_ns, SHA[r]]
    if os.path.exists(mark) and json.load(open(mark)) == key:
        return r, "ok"
    if sha_file(p) != SHA[r]:
        return r, "sha256 mismatch"
    os.makedirs(os.path.dirname(mark), exist_ok=True)
    json.dump(key, open(mark, "w"))
    return r, "ok"


if __name__ == "__main__":
    j = sys.argv[1:] == ["judge"]
    want = [r for r in list(SHA) + list(SIZE) if r.startswith("models/judge/") == j]
    for r in want:
        link(r)
    big = os.path.join(BASE, "models/judge/consolidated.safetensors")
    if j and not (os.path.exists(big) and os.path.getsize(big) == 48022792280):
        print("verify: judge not complete yet", flush=True)
        sys.exit(2)
    with ProcessPoolExecutor(8) as ex:
        res = dict(ex.map(check, want))
    bad = {k: v for k, v in res.items() if v != "ok"}
    print("verify:", len(res) - len(bad), "ok", "bad:", json.dumps(bad), flush=True)
    if bad and not j:
        for d, _, fs in os.walk(BASE):
            if os.path.relpath(d, BASE).split(os.sep)[0] in ("data", "models", "x"):
                for f in fs:
                    print("  have", os.path.relpath(os.path.join(d, f), BASE), os.path.getsize(os.path.join(d, f)))
    sys.exit(1 if bad else 0)
