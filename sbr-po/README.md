# SBR-PO trên Bảng 1 của INTUITOR (Qwen2.5-1.5B và 3B)

Chỉ train phương pháp của mình; số của GRPO, INTUITOR lấy từ [bài báo](https://arxiv.org/abs/2505.19590). Model, dữ liệu (MATH) và cấu hình giống bài, **khác một điểm**: mỗi lượt sinh cập nhật 2 lần (bài: 1 lần), vì cập nhật 1 lần thì hàm h của SBR-PO không có tác dụng. Phải ghi điều này khi báo cáo.

| Tên | Thưởng | So với |
|---|---|---|
| `sbrpo` | đáp án đúng | GRPO |
| `sbrpo-sc` | self-certainty | INTUITOR |

1.5B chạy trên GPU 2,3 và 3B trên GPU 4,5, song song. Mỗi model: một GPU cho vLLM, một GPU để train. Đổi GPU và các tham số ở đầu `project_commands.sh`. Khi chạy không cần mạng.

## Cách chạy: sửa phần đầu của `commands.sh`

**Bước 1. Cài môi trường** (một lần)

```
#i sbr-po.txt
#sbr-po
#v1
```

**Bước 2. Tải model và dữ liệu** (một lần, khoảng 20 GB): thay phần đầu bằng toàn bộ nội dung [`download.txt`](download.txt), rồi tới hai dòng `#sbr-po-data` và `#v1`.

**Bước 3. Chạy**

```
#1 +600
#sbr-po
#v1
```

Trong thân file chỉ để mở hai dòng, dòng của project khác thì thêm `#`:

```bash
cd ./sbr-po
bash ./project_commands.sh
```

Thứ tự: kiểm tra GPU → chấm checkpoint GRPO của tác giả (phải gần bài báo) → train và chấm `sbrpo` → train và chấm `sbrpo-sc`. Bị dừng giữa chừng thì gửi lại job này (`#v1` đổi thành `#v2`) tới khi log ghi `ALL DONE`. Muốn dừng job đang chạy để chạy lại: thêm `bash ./stop.sh` ở giữa hai dòng trên (chỉ dừng job `sbr-po`).

**Bước 4. Xem log, lấy kết quả** (zip cập nhật 30 phút một lần, luôn dưới 20 MB)

```
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/sbr-po/output/sbr-po.log,/mnt/local/aiskylimit_new_nothingnew_2/sbr-po/output/download.zip +a
#sbr-po
#v1
```

## Đọc kết quả

| Thấy trong log | Làm gì |
|---|---|
| `ERROR: GPU ... chi con ... MiB trong` | GPU có người dùng: chờ, hoặc đổi `GPU_15B` / `GPU_3B` |
| `CANH BAO: ... cua checkpoint tac gia` | Cách chấm đang lệch bài báo, chưa so sánh được |
| `max delta_std` quanh hoặc trên 10 | Model đi quá xa mỗi lượt: đặt `NUM_ITERATIONS=1` |
| `Collapse at step` | Model bị sập, script tự dừng phương pháp đó và chạy tiếp cái sau |

Chưa chấm LiveCodeBench (phải chạy code do model sinh ra) và AlpacaEval (cần API của OpenAI).
