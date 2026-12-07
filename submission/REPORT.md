# LAB 21 · Báo cáo (1 trang)

Nhóm: Đoàn Sỹ Hưng (trưởng nhóm), Phạm Thanh An · Máy: Colab T4 (Tesla T4 16 GB; train fp16, đánh giá HF fp32) · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-Nhom2Nguoi-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF Q4_K_M: https://drive.google.com/drive/folders/1vQbgu6-ea7bHjnOf53FvmPZHdcq2t9Ag?usp=drive_link (`n21-lora.zip`, `n21-Q4_K_M.gguf`) · Công cụ AI đã dùng: Claude Code (Claude): sửa script bước 4, đọc lỗi.

## 1 · Mask audit
Row mẫu A-0002, quyết định 3/4: 37 / 1194 token được tính loss (3.1%), tool result bị tính loss: False, prompt inference là prefix của text train: True (`results/mask_audit.json`).
Loss chỉ rơi vào quyết định cuối của mỗi row: một khối `<tool_call>…</tool_call><|im_end|>`; system prompt, câu hỏi user, các lượt gọi tool trước và mọi `<tool_response>` đều chỉ là context. Tool result bị loại vì đó là lời của môi trường, không phải của model: train lên nó là dạy model tự bịa kết quả tool. Mỗi quyết định thành một row riêng vì template Qwen3 render lượt assistant cuối khác các lượt trước (khối `<think>` rỗng), nên render cả trajectory thì chỉ 1/4 lượt có prompt inference là prefix của text train.

## 2 · Train
Config: LoRA r=16, α=32, dropout 0.05, target all-linear, lr 2e-4, 1 epoch, effective batch 8, max_length 1536, seed 21, fp16 trên T4 · rows: 1040 · thời gian: 11.9 phút.
Dữ liệu: 1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng → 1040 row (mỗi quyết định một row); 1,118,648 token, 34,400 token supervised (3.1%); 10,092,544 tham số train được / 606,142,464 (`results/train_meta.json`).
Loss giảm nhanh từ 0.645 (step 5) xuống 0.090 (step 20) rồi quanh 0.001–0.004 ở cuối (130 step, train_loss trung bình 0.058 theo log train trong notebook): model đã khớp gần như hoàn toàn phần quyết định (trung bình khoảng 33 token supervised mỗi row) trên tập train. Loss chỉ đo khả năng lặp lại đúng token của dữ liệu train (lại chỉ 3.1% token), không nói model có gọi tool đúng thứ tự, đúng luật và để database ở đúng state trên task dev chưa thấy hay không; loss thấp cũng có thể là học thuộc. Vì vậy nhóm không chọn hay đánh giá adapter theo loss mà theo pass^k ở bước 3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 dev task mỗi contract, temperature 0.7, cùng task IDs cho base và adapted (`results/compare.json`, `results/summary.md`). Mọi run đều `live`.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (4-shot) | 0.27 (0.2667) | 13283 |
| adapted | zero | 0.95 | 3434 |
| regression: contract còn lại (SQL) | base → adapted (cùng prompt few) | 0.17 → 0.35 (0.1667 → 0.35, Δ +0.1833) | 1816 → 1328 |

Base zero-shot (tool): pass^k 0.07, 16631 tokens / solved. Prompt tok/call: base few 1920, adapted zero 1053.

Kết luận: Trên contract A (tool-call), adapter với prompt zero thắng rõ prompt tốt nhất của base: pass^k 0.27 → 0.95 trên cùng 60 dev task, k = 3. Adapter còn rẻ hơn: prompt mỗi call 1053 token thay vì 1920 (không cần ví dụ trong prompt), tokens / solved 13283 → 3434. Còn 3 task chưa đạt 3/3 (A-0179, A-0212, A-0300; 4 lượt hỏng): kết thúc mà không xe nào đổi trạng thái dù task cần 1, gán xe trước `get_shipment`, từ chối mà không tra lô. Cái phải trả: 11.9 phút train trên T4, một adapter phải lưu và export, và adapter chỉ được train cho bộ tool, luật và schema này (đổi contract thì phải train và đo lại).
Regression trên contract B (SQL, không train): không thấy tụt, 11 task đạt 3/3 thêm và không task nào mất. Phần tăng chủ yếu đến từ format: base hỏng 58 / 180 lượt vì không trả đúng một khối ```` ```sql ````, adapted không hỏng lượt nào vì format (0.68 → 1.00). Chỉ tính các lượt đúng format thì tỉ lệ PASS là 50 / 122 = 41% (base) và 69 / 180 = 38% (adapted). Vì vậy nhóm kết luận "không thấy regression", không kết luận "adapter viết SQL giỏi hơn".

## 4 · Export
30 dev task tool đầu tiên (`--limit 30`), k = 3, prompt zero; template có trong GGUF: true, cùng task IDs: true (`results/export.json`).

| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 30 task) | — | 0.97 (0.9667) |
| n21-f16.gguf | 1198.2 | 0.97 (0.9667) |
| n21-Q8_0.gguf | 639.4 | 0.97 (0.9667) |
| n21-Q4_K_M.gguf | 396.7 | 0.87 (0.8667) |

Ghi chú đo: GGUF được serve bằng llama.cpp b12977 (bản CUDA) trên T4 với `-ngl 99`. Nhóm sửa `steps/4_export.py` và `labkit/export.py` để llama-server dùng GPU (bản gốc truyền `-ngl 0` nên serve trên CPU, rất chậm); cách chấm, task và k không đổi.
Chat template có nằm trong GGUF (4168 ký tự, llama-server chạy `--jinja` dùng chính bản này). f16 và Q8_0 không mất điểm: pass^k 0.9667 như trước export, mỗi bản hỏng 1 / 90 lượt (task hỏng là A-0044, còn bản HF hỏng ở A-0179). Q4_K_M (nhỏ hơn f16 khoảng 3 lần) **có mất điểm**, xuống 0.87: 4 task (A-0036, A-0044, A-0084, A-0186) không đạt 3/3, pass^1 0.94; 3 trong 5 lượt hỏng là chọn sai loại xe (truck, cần van). Nên dùng Q8_0; Q4_K_M đổi độ ổn định lấy dung lượng. Không so tokens / solved giữa HF và GGUF: số 3434 của HF tính trên 60 task, còn Q8_0 (2990) chỉ trên 30 task. Prompt mỗi call gần bằng nhau (1029–1032 với GGUF, 1053 với HF).

## 5 · Điều chúng tôi chưa chắc
Ghi chú đo: bước 3 chạy với `--batch 4` (batch mặc định 16 bị CUDA OOM trên T4); bước 4 chỉ chạy lại 30 / 60 dev task.
- **Cỡ mẫu nhỏ:** 60 dev task mỗi contract, k = 3, temperature 0.7; một task đổi kết quả là pass^k đổi khoảng 0.017 (0.033 ở export 30 task). Chênh 0.27 → 0.95 ở tool quá lớn để là nhiễu; con số chính xác của SQL và Q4_K_M thì không nên tin quá.
- **Một config, một seed (21):** báo cáo không đo kết quả dao động thế nào nếu train lại hay đổi rank / lr.
- **Dev cùng phân phối với train:** task dev khác `task_id` (split theo task, script `assert`), nhưng đều sinh từ cùng một thế giới LogiX synthetic, cùng kiểu câu và luật; 0.95 chưa nói được gì về yêu cầu thật hoặc cách diễn đạt khác.
- **Checker là giới hạn trên:** PASS chỉ đúng bằng checker (v3) chấm đúng; lỗi mà checker không bắt được thì không hiện trong số.
- **Export chỉ đo 30 / 60 task**, trên backend khác (llama.cpp so với transformers fp32), nên khác biệt sau export là của cả quantize lẫn backend, không tách riêng được.
