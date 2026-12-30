"""Tạo 11 bộ dữ liệu từ file có sẵn trong arot/data và file đã tải trong raw/ rồi đối chiếu với Bảng 12 của bài. Không cần mạng.

    python prepare_data.py <BASE>/raw <BASE>/work
20news.json.xz là đúng các hàng mà code gốc lấy từ sklearn.fetch_20newsgroups(subset="train") với np.random.seed(42).
"""
import gzip
import hashlib
import json
import lzma
import os
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import common as C
from official import EXPECT

raw, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
src, ds = C.ROOT / "data", work / "dataset"
FAKE = "59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60"  # fake_job_postings.csv trên Kaggle
if ds.exists():
    shutil.rmtree(ds)  # chỉ gồm file do chính script này tạo
for d in EXPECT:
    (ds / d).mkdir(parents=True)

fake = [f for f in raw.rglob("fake_job_postings.csv") if f.is_file()]
if not fake:
    sys.exit(f"ERROR: không thấy fake_job_postings.csv trong {raw}. Chạy job '#d' với arot/download.txt trước.")
if hashlib.sha256(fake[0].read_bytes()).hexdigest() != FAKE:
    sys.exit(f"ERROR: {fake[0]} khác bản gốc trên Kaggle, tải lại")
shutil.copy(fake[0], ds / "fakejob" / "fake_job_postings.csv")
(ds / "vifd" / "carclaims.csv").write_bytes(gzip.decompress((src / "carclaims.csv.gz").read_bytes()))
shutil.copy(src / "seismic-bumps.arff", ds / "seismic")
for d in ("ecoli", "lymphography"):
    shutil.copy(src / f"{d}.pkl", ds / d / "data.pkl")
for d, v in json.loads(lzma.decompress((src / "20news.json.xz").read_bytes()).decode("utf-8", "surrogatepass")).items():
    with open(ds / d / "data.pkl", "wb") as f:
        pickle.dump((pd.DataFrame({"text": v["text"]}), np.array(v["y"], dtype=np.int64)), f)

os.chdir(work)
from evaluate.data_utils import load_dataset  # noqa: E402
for d, want in EXPECT.items():
    X, y = load_dataset(d, "dataset")
    got = (len(X), int(np.sum(np.asarray(y) == 1)))
    assert got == want, f"{d}: có {got}, cần {want} (Bảng 12)"
    C.load_split(d, "dataset")  # tạo sẵn file chia để các việc chạy song song không ghi trùng nhau
print("DỮ LIỆU KHỚP BẢNG 12")
