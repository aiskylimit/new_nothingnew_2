# SBR-PO trên Bảng 1 của INTUITOR (Qwen2.5-1.5B và 3B)

Chỉ train phương pháp của mình; số của GRPO, INTUITOR lấy từ [bài báo](https://arxiv.org/abs/2505.19590). Model, dữ liệu (MATH), 58 lượt sinh, learning rate và `beta` giống bài. **Khác hai điểm, phải ghi khi báo cáo:**

- Mỗi lượt sinh cập nhật nhiều lần (bài: 1 lần), vì cập nhật 1 lần thì hàm h của SBR-PO không có tác dụng.
- Phạt KL bị chặn với token mà `log(pi0/pi)` vượt 5 (`KL_CAP`), vì một token như vậy từng làm gradient vọt từ 0.07 lên 3571.

Các bộ tham số chạy lần lượt (`CONFIGS` ở đầu `project_commands.sh`), xong bộ nào có điểm bộ đó:

| Tên run | Cập nhật mỗi lượt | tau | gamma | Để trả lời |
|---|---|---|---|---|
| `sbrpo` (đã có) | 2 | 0.1 | 2 | lần chạy đầu, để so |
| `u4_tau0.1_g2` | 4 | 0.1 | 2 | cập nhật nhiều hơn có tốt hơn không |
| `u4_tau0.3_g2` | 4 | 0.3 | 2 | phần kéo lại mạnh hơn có giúp không |
| `u4_tau0.1_g1` | 4 | 0.1 | 1 | bớt dồn trọng số vào câu khó có giúp không |

**Chọn bộ tham số bằng cột MATH-val**, không bằng điểm Bảng 1 (như vậy là tune trên tập test). MATH-val là 4.500 câu MATH test không nằm trong MATH500.

1.5B chạy trên GPU 2,3 và 3B trên GPU 4,5, song song. Mỗi model dùng cả hai GPU cho mọi việc: cùng sinh câu trả lời, cùng train, cùng chấm điểm. Đổi GPU và các tham số ở đầu `project_commands.sh`. Khi chạy không cần mạng.

## Cách chạy: sửa phần đầu của `commands.sh`

**Bước 1. Cài môi trường** (một lần)

```
#i sbr-po.txt
#sbr-po
#v1
```

**Bước 2. Tải model và dữ liệu** (một lần, khoảng 10 GB): thay phần đầu bằng toàn bộ nội dung [`download.txt`](download.txt), rồi tới hai dòng `#sbr-po-data` và `#v1`.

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

Thứ tự: kiểm tra GPU → train → chấm điểm. Muốn thêm bộ tham số thì sửa `CONFIGS`. Bị dừng giữa chừng thì gửi lại job này (`#v1` đổi thành `#v2`) tới khi log ghi `ALL DONE`. Muốn dừng job đang chạy để chạy lại: thêm `bash ./stop.sh` ở giữa hai dòng trên (chỉ dừng job `sbr-po`).

**Bước 4. Xem log, lấy kết quả** (cập nhật 30 phút một lần, mỗi file dưới 20 MB; nhiều quá thì có thêm `download_extra_01.zip`, dòng cuối của log ghi sẵn lệnh tải)

```
#2 -f-/mnt/local/aiskylimit_new_nothingnew_2/sbr-po/output/sbr-po.log,/mnt/local/aiskylimit_new_nothingnew_2/sbr-po/output/download.zip +a
#sbr-po
#v1
```

## Đọc kết quả

Trong `download.zip` (danh sách đầy đủ ở `DOC_TRUOC.md`): `results.md` (bảng điểm), `analysis.md` (so từng câu với lần chạy đầu, quá trình train, `Δ` có hoạt động không, câu hỏi nào còn yếu, sai kiểu gì), `runs/*/rollouts.jsonl` (đúng/sai, độ dài và `Δ` của mọi câu trả lời lúc train).

| Thấy trong log | Làm gì |
|---|---|
| `CHO GPU: can ... MiB moi GPU` | Không cần làm gì: model đó tự chạy khi GPU của nó đủ bộ nhớ (không cần trống hẳn), model kia vẫn chạy |
| `max delta_std` quanh hoặc trên 10 | Model đi quá xa mỗi lượt: giảm số lần cập nhật trong `CONFIGS` |
| `Collapse at step` | Model bị sập, script tự dừng bộ tham số đó và chạy tiếp bộ sau |

Chưa chấm LiveCodeBench (phải chạy code do model sinh ra) và AlpacaEval (cần API của OpenAI).
