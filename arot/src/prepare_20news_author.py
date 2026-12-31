"""Lấy 6 bộ 20news đúng mẫu của tác giả DiSPaT, từ kho HoangTran223/AnoLLM_SmolLM-Data_Ours đã tải về. Không cần mạng.

    python prepare_20news_author.py <BASE>/raw/dispat_author <BASE>/work/dataset_author
Code gốc lấy mẫu 20news bằng np.random mà không đặt seed, nên mỗi lần tạo ra hàng khác nhau; muốn giống phải dùng đúng file của họ.
File pickle tải từ mạng nên chỉ cho phép đọc bảng và mảng, không cho chạy hàm khác.
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECT = {"20news-0": (3090, 154), "20news-1": (2514, 125), "20news-2": (2497, 124), "20news-3": (615, 30), "20news-4": (1657, 82), "20news-5": (1532, 76)}


class Safe(pickle.Unpickler):
    def find_class(self, mod, name):
        ok = (mod, name) in {("builtins", "slice"), ("copyreg", "_reconstructor"), ("builtins", "object")} \
            or (mod.startswith("numpy") and name in {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}) \
            or (mod.startswith("pandas") and name in {"DataFrame", "BlockManager", "Index", "RangeIndex", "_new_Index", "new_block", "_unpickle_block", "BlockPlacement"})
        if not ok:
            raise pickle.UnpicklingError(f"không cho phép {mod}.{name}")
        return super().find_class(mod, name)


def main():
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    for d, want in EXPECT.items():
        src, dst = raw / "dataset" / d / "data.pkl", out / d / "data.pkl"
        if dst.exists():
            continue
        if not src.is_file():
            sys.exit(f"ERROR: thiếu {src}. Chạy job '#d' với arot/download_dispat_author.txt trước, hoặc bỏ 20news khỏi DATASETS.")
        with open(src, "rb") as f:
            X, y = Safe(f).load()
        y = np.asarray(y).astype(np.int64)
        assert list(X.columns) == ["text"] and (len(X), int(y.sum())) == want, f"{d}: {X.shape}, {int(y.sum())} bất thường, cần {want}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump((pd.DataFrame({"text": [str(t) for t in X["text"]]}), y), f)
        os.replace(tmp, dst)
    print("20news của tác giả: đủ 6 bộ, đúng số hàng")


if __name__ == "__main__":
    main()
