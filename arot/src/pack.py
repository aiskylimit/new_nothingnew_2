"""Gom mọi thứ cần tải về vào MỘT thư mục nhỏ hơn 20 MB: output/download.

    python src/pack.py <BASE>/output/analyze
Trong đó: results.json, REPORT.md, tables/ và scores_by_row.npz để đọc ngay; analysis.zip chứa log train, số đo cơ chế, vết token, log lỗi.
Nếu số liệu thô nhiều hơn mức đó thì phần ít quan trọng nhất (điểm chi tiết từng hoán vị) sang output/download_extra_01, 02, ... mỗi thư mục cũng dưới 20 MB.
Bản đầy đủ luôn còn nguyên trong output/analyze.
"""
import shutil
import sys
import zipfile
import zlib
from pathlib import Path

LIMIT = 19 * 10**6
OUT = Path(sys.argv[1]).resolve()
NAME = "download" if OUT.name == "analyze" else OUT.name + "_download"
FIRST = ("results.json", "REPORT.md", "progress.log", "times.tsv", "gen_backend.tsv", "scores_by_row.npz")


def rank(q):
    """Thứ tự ưu tiên trong analysis.zip."""
    r = q.relative_to(OUT)
    top, s = r.parts[0], str(r)
    if top in ("train", "env"):
        return 0, s
    if top == "probe":
        return (1 if "trace_" not in s else 2), s
    if top == "tables":
        return 1, s
    if top == "logs":
        return 3, s
    return (4 if "_r3" in q.stem or q.stem in ("raw", "sft") else 5), s


def size_in_zip(q):
    b = q.read_bytes()
    return len(zlib.compress(b, 6)) + 300


files = sorted(q for q in OUT.rglob("*") if q.is_file() and not q.name.startswith(("tmp_", "w_tmp_")))
tmp = OUT.with_name(NAME + "_tmp")
shutil.rmtree(tmp, ignore_errors=True)
main = tmp / "main"
main.mkdir(parents=True)
used, rest = 0, []
for q in files:
    r = q.relative_to(OUT)
    plain = str(r) in FIRST or (r.parts[0] == "tables" and not q.name.startswith(("rows_", "learning_curve_full", "columns_full")))
    if plain and used + q.stat().st_size < LIMIT * 0.6:
        (main / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(q, main / r)
        used += q.stat().st_size
    else:
        rest.append(q)
rest.sort(key=rank)
part, box, z = 0, main, zipfile.ZipFile(main / "analysis.zip", "w", zipfile.ZIP_DEFLATED)
for q in rest:
    r, n = q.relative_to(OUT), size_in_zip(q)
    if n > LIMIT - 10**5:  # một file nén vẫn quá lớn: chỉ lấy phần đầu và cuối, bản đủ nằm trên server
        b = q.read_bytes()
        z.writestr(str(r) + ".cut", b[:10**6] + b"\n...\n" + b[-10**6:])
        used += 2 * 10**6
        continue
    if used + n > LIMIT:
        z.close()
        part, used = part + 1, 0
        box = tmp / f"extra_{part:02d}"
        box.mkdir()
        z = zipfile.ZipFile(box / f"analysis_extra_{part:02d}.zip", "w", zipfile.ZIP_DEFLATED)
    z.write(q, r)
    used += n
z.close()
for old in OUT.parent.glob(NAME + "_extra_*"):
    shutil.rmtree(old)
shutil.rmtree(OUT.with_name(NAME), ignore_errors=True)
main.rename(OUT.with_name(NAME))
for b in sorted(tmp.glob("extra_*")):
    b.rename(OUT.with_name(f"{NAME}_{b.name}"))
tmp.rmdir()
big = []
for b in sorted(OUT.parent.glob(NAME + "*")):
    n = sum(q.stat().st_size for q in b.rglob("*") if q.is_file())
    print(f"{b}: {n / 1e6:.1f} MB")
    big += [b] if n >= 20 * 10**6 else []
sys.exit(1 if big else 0)
