# Phân tích bảng "Answer steps": ALERD có phải chỉ thưởng cho các step nhắc lại đáp án?

**Kết luận:** câu trả lời là không. Ở cả ba student, trên 91% trọng số loss của ALERD nằm ở các step không chứa đáp án. Phần trọng số dồn thêm cho step chứa đáp án, so với SFT đều, chưa tới 1 điểm phần trăm của tổng loss (Enrichment 1.01–1.23x). Trong step chứa đáp án, chuỗi đáp án chỉ chiếm 8–16% số token, theo trung vị là 9–18%.

Nguồn số liệu:
- Stage `answer_stats` (`sgl.diagnostics.answer_steps`) ghi ra `rebuttal/answer-steps/<track>/summary.json`.
- Bảng được in bằng `phase2_report.py --answer-steps`, lấy log job ngày 2026-11-29.
- Dữ liệu train là s1K-1.1 (trace DeepSeek-R1), tách step theo câu.

Cấu hình ALERD (IWC-Stable trên answer gain):
- τ = 1, c = 2, λ = 0.5.
- Không dùng spectral gate.

---

## 1. Bảng gốc

| Track | Def | Samples | Answer steps | Step share | Token share | Ans tok / step tok | Per step mean | p10 | median | p90 | Bare steps | Weight share | Enrichment | Gain share |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25-7b-s1k | boxed | 939 | 2134 | 0.63 | 1.19 | 15.75 | 22.69 | 4.65 | 17.65 | 48.89 | 59.33 | 1.47 | 1.23x | 2.55 |
| qwen25-7b-s1k | mention | 939 | 15356 | 4.54 | 7.07 | 8.55 | 13.08 | 2.78 | 9.41 | 27.59 | 36.53 | 7.69 | 1.09x | 6.93 |
| qwen3-8b-s1k | boxed | 939 | 2134 | 0.63 | 1.19 | 15.75 | 22.69 | 4.65 | 17.65 | 48.89 | 59.33 | 1.21 | 1.01x | 1.05 |
| qwen3-8b-s1k | mention | 939 | 15356 | 4.54 | 7.07 | 8.55 | 13.08 | 2.78 | 9.41 | 27.59 | 36.53 | 7.36 | 1.04x | 4.79 |
| r1-qwen-1.5b-s1k | boxed | 939 | 2119 | 0.63 | 2.32 | 8.35 | 15.62 | 2.14 | 9.68 | 37.04 | 31.62 | 2.61 | 1.13x | 2.59 |
| r1-qwen-1.5b-s1k | mention | 939 | 15260 | 4.53 | 7.98 | 7.57 | 12.12 | 2.63 | 8.77 | 25.00 | 32.80 | 8.81 | 1.10x | 7.47 |

Mọi số đều tính bằng %, trừ Samples, Answer steps và Enrichment.

### Hai cách định nghĩa "step chứa đáp án"

Đáp án ở đây là `\boxed{...}` cuối cùng của response, tức đúng đáp án mà answer gain dùng để probe.

- **boxed** (định nghĩa chặt): step viết đáp án bên trong `\boxed{}`. Thực chất đây là câu chốt đáp án.
- **mention** (cận trên): chuỗi đáp án xuất hiện ở bất kỳ đâu trong step, đứng như một term riêng. Đáp án ngắn như `2` cũng khớp với những chữ "2" không liên quan. Vì vậy tỷ lệ mention bị thổi lên, coi như giới hạn trên.

### Ý nghĩa từng cột

Các cột "share" đều gộp chung toàn corpus.

| Cột | Công thức | Đọc là |
|---|---|---|
| Step share | số step chứa đáp án / tổng số step | step chứa đáp án hiếm đến mức nào |
| Token share | token của các step đó / tổng token response | phần trace mà SFT đều dành cho các step đó |
| Ans tok / step tok | token của chuỗi đáp án / token của step chứa đáp án (gộp) | đáp án chiếm bao nhiêu trong chính step của nó |
| Per step mean / p10 / median / p90 | cùng tỷ lệ trên, tính riêng từng step, mỗi step đếm một lần | phân bố của tỷ lệ đó |
| Bare steps | % step chứa đáp án có dưới 10 token "other" | step gần như chỉ nhắc lại đáp án |
| Weight share | trọng số loss trên các step đó / tổng trọng số loss | phần loss ALERD thực sự dành cho các step đó |
| Enrichment | Weight share / Token share | 1.00x nghĩa là giống SFT đều; lớn hơn 1 là ALERD ưu tiên |
| Gain share | gain dương của các step đó / tổng gain dương | tín hiệu answer gain dồn vào đâu |

Token "other" là token không thuộc chuỗi đáp án và có chữ hoặc số, đã loại các cụm câu chốt như `\boxed`, "the final answer is", "therefore".

---

## 2. Số phái sinh (tính lại từ bảng)

| Track | Def | Answer steps / trace | Độ dài step chứa ĐA so với step TB | Token đáp án / toàn response | Trọng số trên step KHÔNG chứa ĐA | Trọng số dồn thêm so với SFT (điểm %) | Enrichment của trọng số thô (trước λ) | Gain share / Token share |
|---|---|---|---|---|---|---|---|---|
| 7B | boxed | 2.27 | 1.9x | 0.19% | 98.5% | +0.28 | 1.47x | 2.14x |
| 7B | mention | 16.4 | 1.6x | 0.60% | 92.3% | +0.62 | 1.18x | 0.98x |
| 8B | boxed | 2.27 | 1.9x | 0.19% | 98.8% | +0.02 | 1.03x | 0.88x |
| 8B | mention | 16.4 | 1.6x | 0.60% | 92.6% | +0.29 | 1.08x | 0.68x |
| 1.5B | boxed | 2.26 | 3.7x | 0.19% | 97.4% | +0.29 | 1.25x | 1.12x |
| 1.5B | mention | 16.3 | 1.8x | 0.60% | 91.2% | +0.83 | 1.21x | 0.94x |

Cách tính từng cột:
- **Answer steps / trace**: Answer steps / 939.
- **Độ dài tương đối**: Token share / Step share.
- **Token đáp án / toàn response**: Token share × Ans tok/step tok.
- **Trọng số trên step không chứa đáp án**: 100 − Weight share.
- **Dồn thêm**: Weight share − Token share.
- **Enrichment thô**: 2·Enrichment − 1.
  - Trọng số IWC-Stable là w = (1−λ) + λ·r, với r là `exp(clip(z, ±c)/τ)`, rồi chuẩn hóa để mỗi trace giữ nguyên tổng khối token (`src/sgl/allocation/iwc.py:50`).
  - Với λ = 0.5, ta có E = 0.5 + 0.5·E_thô. Đẳng thức này đúng khi gộp toàn corpus, vì cả w lẫn r đều có tổng theo token bằng số token.

Tổng số step vào khoảng 338 nghìn, tức khoảng 360 step mỗi trace.

---

## 3. Đọc kết quả

### 3.1 Step chứa đáp án rất hiếm

- **Định nghĩa boxed**: khoảng 2.3 step mỗi trace, chiếm 0.63% số step và 1.2–2.3% số token.
- **Định nghĩa mention**: khoảng 16 step mỗi trace, chiếm 4.5% số step và 7–8% số token. Đây là cận trên.

Vì các step này quá ít, kể cả khi ALERD dồn trọng số mạnh cho chúng, phần lớn loss vẫn nằm ở chỗ khác. Mục 3.3 cho thấy ALERD thậm chí không dồn mạnh.

### 3.2 Trong step chứa đáp án, phần lớn là nội dung khác, nhưng nhiều step boxed rất ngắn

- **Số gộp**: chuỗi đáp án chỉ chiếm 8–16% token của step chứa nó, nghĩa là 84–92% là chữ khác.
- **Theo từng step**: trung vị 9–18%, p90 25–49%. Chỉ khoảng 10% step boxed có đáp án chiếm từ nửa step trở lên.
- **Mean theo step cao hơn số gộp** (22.7 so với 15.8 ở 7B boxed): step ngắn có tỷ lệ đáp án cao, step dài kéo số gộp xuống.
- **Token đáp án trên toàn response chỉ là 0.19% (boxed) và 0.60% (mention)**, giống nhau ở cả ba tokenizer. Đây là con số dễ trích nhất.

Có một chỗ cần nói thẳng:
- Cột Bare steps cho thấy 59% step boxed của 7B/8B và 32% của 1.5B có dưới 10 token "other". Nghĩa là phần lớn step boxed đúng là câu chốt ngắn kiểu "So the answer is \boxed{5}".
- Tỷ lệ token đáp án vẫn thấp vì câu chốt có cả cụm từ dẫn và ký hiệu LaTeX, không phải vì trong câu có lập luận.
- Nên viết trong rebuttal là "step chứa đáp án gồm một tỷ lệ đáng kể các câu chốt ngắn, nhưng chúng chiếm rất ít token và trọng số". Không nên viết là "step chứa đáp án chủ yếu là lập luận".

### 3.3 ALERD gần như không ưu tiên step chứa đáp án

Đây là phát hiện chính.

- **Weight share** gần bằng Token share. Enrichment là 1.01–1.23x (boxed) và 1.04–1.10x (mention).
- **Điểm % dồn thêm so với SFT đều**: lớn nhất là +0.83 (1.5B mention), nhỏ nhất là +0.02 (8B boxed). Như vậy so với SFT đều, ALERD chuyển chưa tới 1% tổng loss sang các step này.
- **Bỏ phần nội suy λ đi, trọng số thô vẫn chỉ ưu tiên 1.03–1.47x.** Vậy việc ALERD gần như trung tính với step chứa đáp án không chỉ do λ = 0.5 làm loãng, mà có từ chính tín hiệu gain sau khi chuẩn hóa và clip.
- **Hệ quả**: 91–99% trọng số loss của ALERD nằm ở các step không chứa đáp án. Nếu ALERD có lợi hơn SFT đều, lợi thế đó phải đến từ cách nó phân bổ lại trọng số giữa các step lập luận, không phải từ việc thưởng cho câu chốt đáp án.

### 3.4 Answer gain cũng không dồn vào step chứa đáp án

So Gain share với Token share:
- **mention**: tỷ lệ là 0.68–0.98x, tức các step này nhận ít gain dương hơn tỷ lệ token của chúng.
- **boxed**: 7B là 2.14x, 1.5B là 1.12x, còn 8B chỉ 0.88x.
  - Ở 7B, câu chốt `\boxed{}` thật sự có gain cao theo từng token.
  - Ở 8B thì không. Có thể Qwen3-8B đã tự tin vào đáp án từ trước khi đến câu chốt. Đây là giả thuyết, chưa kiểm chứng.
- **Ở 7B boxed, gain tập trung 2.14x nhưng trọng số cuối chỉ 1.23x.** Biến đổi IWC-Stable (z-score trong trace, clip ±2, τ = 1, λ = 0.5) nén mạnh tín hiệu, nên không step nào nhận trọng số quá lớn. Đây là tính chất "Stable" của thiết kế.

### 3.5 Khớp với số "66% trace có step gain cao nhất chứa đáp án" trong paper

Hai số nghe có vẻ mâu thuẫn nhưng thực ra không:
- **Paper và bảng W4a nói**: step có gain cao nhất *thường* chứa đáp án, cụ thể khoảng 64–66% trace khi tính theo mention.
- **Bảng này nói**: *tổng* gain dương và *tổng* trọng số của các step chứa đáp án chỉ là vài phần trăm.

Như vậy, step đứng đầu một trace có thể chứa đáp án, nhưng trace có khoảng 360 step, và phần lớn gain cùng trọng số rải trên các step còn lại.

Lưu ý: W4a đo trên 966 trace P-ALIGN của student 1.5B, không phải s1K-1.1. Nên so hai bảng theo xu hướng, không so từng con số.

---

## 4. Những điểm cần lưu ý trước khi trích số

1. **Hàng 7B và 8B trùng nhau ở mọi cột dữ liệu**, từ Samples đến Bare steps.
   - Hai run dùng chung `data/<model>-s1k`: cùng trace, cùng cách tách step, và tokenizer Qwen2.5/Qwen3 cho cùng số token.
   - Chỉ ba cột cuối khác nhau, vì answer gain do chính từng student chấm.
   - Đây không phải lỗi copy. Nên ghi rõ trong rebuttal để reviewer không nghi.
2. **Step boxed của 1.5B dài gấp khoảng 2 lần của 7B/8B tính theo token**: Token share 2.32% so với 1.19%, trong khi số step gần như bằng nhau (2119 so với 2134). Vì vậy Bare steps của 1.5B cũng thấp hơn (32% so với 59%).
   - Số token đáp án tuyệt đối lại như nhau (0.19% response), nên phần chênh lệch nằm ở token không phải đáp án.
   - Có thể do tokenizer, chat template hoặc cách tách step của track R1 khác. **Chưa kiểm chứng.** Nên mở `rebuttal/answer-steps/r1-qwen-1.5b-s1k/answer-steps.html` xem vài trace trước khi dẫn số Bare steps của 1.5B.
3. **939 trên 1000 trace**: các trace không có `\boxed{}` trong response bị bỏ qua trong phân tích này (`analyze_record` trả về None); trace bị loại ở bước prepare cũng không được tính. Bản thân trace đó vẫn được train.
4. **Định nghĩa mention là cận trên** vì khớp nhầm với đáp án ngắn. Nên trích định nghĩa boxed làm số chính, mention làm giới hạn trên.
5. **Gain share chỉ tính phần gain dương.** Gain âm (step làm giảm xác suất đáp án) không xuất hiện ở cột này, nhưng vẫn ảnh hưởng tới trọng số qua z-score.
6. **Bảng chỉ nói ALERD đặt trọng số ở đâu, không nói vì sao accuracy thay đổi.** Muốn nối với điểm số cần thêm ablation, ví dụ so run 10 (answer-steps: 38.61 / 51.70) với run 1 (ALERD: 40.60 / 51.41) trên 1.5B. Chỉ train trên các step chứa đáp án kém ALERD 2 điểm ở pass@1, khớp với kết luận rằng câu chốt đáp án không phải nguồn lợi thế.
   - **Nhưng ở pass@3, run 10 lại nhỉnh hơn ALERD** (51.70 so với 51.41). Đừng viết là "kém ở mọi metric".
   - Hai run cùng một seed, nên chênh lệch khoảng 1–2 điểm cần thận trọng.

---

## 5. Đoạn có thể đưa vào rebuttal

> **Does ALERD simply reward steps that restate the answer?** No. We measured this on the s1K-1.1 training data of all three students. Steps that write the final answer in `\boxed{}` are 0.63% of all steps (1.2–2.3% of tokens). Steps that mention the answer string anywhere, a loose upper bound, are 4.5% of steps (7–8% of tokens). ALERD assigns these steps 1.2–2.6% (boxed) and 7.4–8.8% (mention) of the total loss weight, which is 1.01–1.23× their share under uniform SFT. ALERD therefore moves less than one percentage point of the loss towards answer steps, and 91–99% of its weight stays on steps that do not contain the answer. The answer string itself is only 0.19% of response tokens (0.60% under the loose definition). Positive answer gain is not concentrated there either: answer steps hold 1.1–2.6% (boxed) and 4.8–7.5% (mention) of it. Consistently, training only on answer-containing steps (1.5B) is 2.0 points below ALERD in average pass@1 (38.61 vs 40.60; pass@3 is on par, 51.70 vs 51.41).

Câu này nên cân nhắc có thêm hay không, vì nó cho thấy minh bạch nhưng cũng tự chỉ ra điểm yếu:

> Many boxed steps are short closing sentences (59% have fewer than 10 tokens besides the answer and stock phrases such as "the final answer is"), but they are too rare to shape the objective.
