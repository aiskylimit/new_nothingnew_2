# AROT: 4 phương pháp trên SmolLM-360M (Bảng 1, 2, 3 của DiSPaT)

Bốn cách train tiếp từ **cùng một checkpoint SFT**, cùng số bước, 11 bộ dữ liệu, seed 42. Thêm seed: sửa `SEEDS` ở đầu `project_commands.sh` rồi chạy lại, kết quả đã có được giữ nguyên.

| Tên trong kết quả | Phương pháp | Chạy riêng |
|---|---|---|
| `sft_cont` | SFT train tiếp (đối chứng) | `bash project_commands_sft.sh` |
| `dispat` | DiSPaT, code và tham số của script gốc | `bash project_commands_dispat.sh` |
| `arot` | AROT của thầy, bản đã sửa | `bash project_commands_arot.sh` |
| `otsp` | OT self-play: OT đo hàng giả sai bao nhiêu, sai nhiều thì đẩy xa | `bash project_commands_otsp.sh` |

Cả 4 chạy cùng lúc trên **2 B200**: GPU 0 chạy `sft_cont` + `otsp`, GPU 1 chạy `arot` + `dispat`. Phương pháp nào xong trước thì GPU đó làm giúp phần còn lại. Khi chạy không cần mạng. Mọi thứ nằm ở `/mnt/local/aiskylimit_new_nothingnew_2/arot/`.

## Cách chạy: sửa 3 dòng đầu của `commands.sh`

**Bước 1. Cài môi trường** (một lần), tạo `/mnt/local/uvenvs/arot`:

```
#i arot.txt
#arot
#v1
```

**Bước 2. Tải model và dữ liệu** (một lần): thay phần đầu bằng toàn bộ nội dung [`arot/download.txt`](download.txt).

**Bước 3. Chạy** (gửi lại tới khi thấy `ALL DONE`):

```
#1 +120
#arot
#v1
```

Trong thân file chỉ để mở hai dòng này:

```bash
cd ./arot
bash ./project_commands.sh
```

Lệnh này tự làm lần lượt: tạo dữ liệu → kiểm tra công thức → chạy thử 20 bước → chạy thật 4 phương pháp → viết báo cáo.
Hết giờ hoặc lỗi thì gửi lại đúng job đó (đổi `#v1` thành `#v2`): phần đã xong được bỏ qua, phần đang train tiếp tục từ bản lưu gần nhất (10 phút một lần).

**Bước 4. Tải kết quả về: một file zip dưới 20 MB**

```
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/arot/output/download.zip +a
#arot
#v1
```

File này có khi chạy xong (nếu chạy nhiều seed thì cập nhật sau mỗi seed). Cuối log có in sẵn các dòng cần dùng.

## Chỉ chạy 2 phương pháp theo cấu hình của tác giả DiSPaT

```bash
cd ./arot
bash ./project_commands_paper.sh
```

GPU 0 chạy `dispat_paper` (nguyên code DiSPaT), GPU 1 chạy `arot_w` (AROT, số hạng phủ định có trọng số từng token, xem `src/evidence.py`). Hai bên cùng checkpoint SFT, lr, batch, số bước, số vòng: bảng `PAPER` trong `src/run.py`.
20news cần đúng file của tác giả vì code gốc lấy mẫu không đặt seed: gửi job tải với nội dung [`download_dispat_author.txt`](download_dispat_author.txt). Chưa có thì bỏ qua 20news.
Kết quả: mục 3b (AUC từng vòng) và 3c (cơ chế) trong `REPORT.md`. Vì sao hai phương pháp hơn kém nhau: mục 3d.
Tạm chỉ chạy 4 bộ: ecoli, vifd, seismic, lymphography. Khi cần thì thêm fakejob, 20news-0 … 20news-5 vào `DATASETS`.
Tune: sửa `AROT_PUSH` (thử 0.3, 1, 2) hoặc `AROT_KAPPA` (thử 10, 20, 50) trong `project_commands_paper.sh` rồi chạy lại. Kết quả cũ được giữ, bảng so các lần thử ở mục 3e.

## Chọn GPU

Sửa đầu file [`project_commands.sh`](project_commands.sh). Chỉ cần **một** lệnh, không cần thêm `&`: code tự mở các việc song song và dùng chung checkpoint SFT.

| Biến | Ý nghĩa |
|---|---|
| `GPU_SFT`, `GPU_OTSP` | mặc định `0` |
| `GPU_AROT`, `GPU_DISPAT` | mặc định `1`; mỗi phương pháp có thể dùng nhiều GPU, ví dụ `1,2` |
| `GPU` | dồn cả 4 phương pháp vào một GPU, ví dụ `GPU=0` |
| `JOBS_PER_GPU` | số việc cùng lúc của mỗi phương pháp trên một GPU (mặc định 1) |
| `MIN_FREE_MB` | GPU còn trống ít hơn mức này thì dừng, không chen vào việc của người khác |
| `DATASETS`, `SEEDS` | đổi phạm vi chạy, ví dụ `DATASETS="vifd ecoli"`, `SEEDS="42 43"` |

## Trong `output/download.zip`

| File | Nội dung |
|---|---|
| `results.json` | kết quả cuối: AUC-ROC, F1, AUC-PR × phương pháp × bộ dữ liệu, trung bình, độ lệch, từng seed, kèm số của bài |
| `REPORT.md` | báo cáo: Bảng 1, 2, 3 rồi tới cơ chế từng phương pháp |
| `tables/*.csv` | các bảng số liệu |
| `scores_by_row.npz` | điểm của từng hàng test, mọi phương pháp và seed |
| `analysis.zip` | log train, trọng số OT, hàng giả, vết từng token, log lỗi |

Nếu số liệu thô nhiều hơn 20 MB, phần còn lại nằm ở `output/download_extra_01.zip`, `02`, …, mỗi file cũng dưới 20 MB.

## Gặp lỗi

| Thấy | Làm |
|---|---|
| `khong co moi truong` | bước 1 chưa chạy hoặc bị lỗi |
| `thieu .../SmolLM-360M`, `không thấy fake_job_postings.csv` | bước 2 chưa chạy hoặc tải thiếu |
| `GPU ... chi con ... MiB trong` | có người đang dùng GPU đó: đổi `GPU` hoặc chờ |
| `CHUYỂN CÁCH SINH HÀNG GIẢ` | không cần làm gì, code tự đổi từ vLLM sang HuggingFace, chỉ chậm hơn |
| `CHUA XONG` | chạy lại đúng lệnh cũ; nếu lặp lại cùng một lỗi thì tải `output/download.zip` (hoặc `output/smoke_download.zip` nếu lỗi ở bước chạy thử) |

Cần khoảng 120 GB đĩa lúc cao điểm. Xong thì chỉ giữ checkpoint cuối của seed 42 (`KEEP_CKPT`).

## Chi tiết phương pháp

- **Số bước:** SFT 2000 bước, sau đó 4 vòng × 2000 bước (Fakejob: 20000). Batch 16 (Ecoli, Fakejob: 4). Chấm bằng 21 hoán vị giống nhau cho mọi model.
- **DiSPaT:** β = 0,1, ε = 0,02, KL. `third_party/DiSPaT` là bản chép nguyên của repo gốc; các khác biệt khi chạy ghi ở đầu `src/official.py`.
- **AROT:** loss `max_v{−ρ(v) − C(y,v)}`, `ρ = β log(π/π_k)`, β = 0,5, C là công thức (5). Bỏ số hạng `Σ π_k ρ = −β KL(π_k‖π)` của (14) vì nó đẩy model ra xa đối thủ.
- **OT self-play:** sinh hàng giả như DiSPaT; OT (Sinkhorn) so ô giả với ô thật cùng cột để ra mức sai `w` (trung bình 1); hàng giả bị đẩy cho tới khi log tỉ lệ ≤ −0,1·w rồi dừng.
  Khác DiSPaT đúng một chỗ trong loss: thay phần kẹp trên, vốn làm hàng giả không có gradient ở đầu mỗi vòng.
- **Bản phụ** ở Vehicle và Ecoli, seed 42: `arot_flat`, `otsp_flat` (OT thay bằng chi phí hoặc trọng số đều), `arot_orig` (loss 14 nguyên bản).

Mọi phương pháp được chấm bằng cả bốn cách. Cách chấm chính được chọn trước khi có kết quả:

| Cách chấm | Ý nghĩa | Chính cho |
|---|---|---|
| `NLL` | cách chấm thường, của bài DiSPaT | `sft_cont`, `dispat`, `arot` |
| `OT-số` | chi phí OT, ở ô số tính theo chênh lệch giá trị thật | bản thứ hai của `arot` (`arot_ot_score`) |
| `Tỉ lệ` | phần model học thêm so với SmolLM gốc và so với SFT | `otsp` |
| `OT` | chi phí OT với công thức (5) | |

AROT báo cả hai bản, chấm thường và chấm OT, từ cùng một model nên không phải train thêm.
Muốn nói lợi ích đến từ phần train thì so với `sft_cont` ở **cùng** cách chấm.
