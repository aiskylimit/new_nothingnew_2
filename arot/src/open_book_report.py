"""Bảng tóm tắt và MỘT file nén (< 20 MB) cho open_book. python open_book_report.py <thư mục kết quả> <file zip> [file log]"""
import json
import os
import sys
import zipfile
from pathlib import Path

O, Z = Path(sys.argv[1]), Path(sys.argv[2])
J = [json.loads(f.read_text()) for f in sorted(O.glob("*.json"))]
v = lambda d, k: f"{d[k]:.1f}" if d.get(k) is not None else "-"  # noqa: E731
L = ["# Viết đóng sách, chấm mở sách", "", "## AUC test: DiSPaT (model xuất phát) và phương pháp", "",
     "| lần chạy | DiSPaT | 5NN | DiSPaT + 5NN | giám khảo, giai đoạn 1 | giám khảo, sau self-play | **PHƯƠNG PHÁP** | hơn DiSPaT |", "|" + "---|" * 8]
for j in J:
    a = j["auc"]
    L.append(f"| {j['name']} | " + " | ".join(v(a, k) for k in ("start", "nn", "start+nn", "open", "open_sp")) + f" | **{v(a, 'start+nn+open_sp')}** | {a['start+nn+open_sp'] - a['start']:+.1f} |" if "start+nn+open_sp" in a else f"| {j['name']} | thiếu open_sp |")
L += ["", "Phương pháp = điểm DiSPaT + 5NN + giám khảo sau self-play, mỗi điểm chia độ rộng trên hàng train. Công thức chốt trước, như nhau cho mọi bộ.", "",
      "## Phân biệt hàng giả do chính model viết (AUC, 50 = không phân biệt được)", "",
      "| lần chạy | đóng sách | mở sách | mở sách, hàng xóm theo ô giữ nguyên | sau self-play | điểm mù % | đẩy được % |", "|" + "---|" * 7]
L += [f"| {j['name']} | " + " | ".join(v(j["tell_fake"], k) for k in ("start", "open", "open_same", "open_sp")) + f" | {100 * j['fakes']['blind']:.0f} | {100 * j['fakes']['pushable']:.0f} |" for j in J]
L += ["", "## Hàng giả có đúng dạng không", "", "| lần chạy | số âm thật | số âm giả | nhãn hợp lệ | viết không dừng | phút | GB |", "|" + "---|" * 7]
L += [f"| {j['name']} | {100 * j['fakes']['neg_real']:.0f}% | {100 * j['fakes']['neg_fake']:.0f}% | " + ("-" if j["fakes"]["valid_label"] is None else f"{100 * j['fakes']['valid_label']:.0f}%")
      + f" | {100 * j['fakes']['cut']:.1f}% | {j['minutes']:.0f} | {j['peak_gb']:.0f} |" for j in J]
(O / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L), flush=True)
n, tmp = 0, Path(f"{Z}.tmp")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as f:
    for q in [*map(Path, sys.argv[3:]), *sorted(q for e in ("REPORT.md", "*.json", "*.jsonl", "*.npz", "*.log") for q in O.glob(e))]:
        if n + q.stat().st_size > 19e6:
            print("Bỏ bớt khỏi file tải về:", q.name)
            continue
        n += q.stat().st_size
        f.write(q, q.name)
os.replace(tmp, Z)
print(f"{Z}: {Z.stat().st_size / 1e6:.1f} MB")
