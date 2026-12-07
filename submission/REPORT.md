# LAB 21 · Báo cáo (1 trang)

Nhóm: Đoàn Sỹ Hưng (trưởng nhóm), Phạm Thanh An · Máy: Colab T4 (Tesla T4 16 GB; train fp16, đánh giá HF fp32) · Adapter: live do nhóm train
Đường: LogiX · Model: Qwen3-0.6B
Repo: K5-L3B-Track3-Day21-Nhom2Nguoi-LoRASFT · Thành viên và đóng góp: xem `TEAM.md`
Link adapter / GGUF: [điền link HF hoặc Drive] · Công cụ AI đã dùng: Claude Code (Claude): sửa script bước 4, đọc lỗi, soạn nháp nhận xét/báo cáo (nhóm đã đọc lại và chịu trách nhiệm nội dung)

## 1 · Mask audit
Row mẫu A-0002, quyết định 3/4: 37 / 1194 token được tính loss (3.1%), tool result bị tính loss: False, prompt inference là prefix của text train: True (`results/mask_audit.json`).
Loss chỉ rơi vào quyết định cuối của mỗi row: một khối `<tool_call>…</tool_call><|im_end|>`; system prompt, câu hỏi user, các lượt gọi tool trước và mọi `<tool_response>` đều chỉ là context. Tool result bị loại vì đó là lời của môi trường, không phải của model: train lên nó là dạy model tự bịa kết quả tool. Mỗi quyết định thành một row riêng vì template Qwen3 render lượt assistant cuối khác các lượt trước (khối `<think>` rỗng), nên render cả trajectory thì chỉ 1/4 lượt có prompt inference là prefix của text train.

## 2 · Train
Config: LoRA r=16, α=32, dropout 0.05, target all-linear, lr 2e-4, 1 epoch, effective batch 8, max_length 1536, seed 21, fp16 trên T4 · rows: 1040 · thời gian: 11.6 phút.
Dữ liệu: 1058 trajectory → 782 sau lọc verdict → 727 sau khử trùng → 1040 row (mỗi quyết định một row); 1,118,648 token, 34,400 token supervised (3.1%); 10,092,544 tham số train được / 606,142,464 (`results/train_meta.json`).
Loss giảm nhanh từ 0.645 (step 5) xuống 0.089 (step 20) rồi quanh 0.001–0.004 ở cuối (130 step, train_loss trung bình 0.058): model đã khớp gần như hoàn toàn phần quyết định (trung bình khoảng 33 token supervised mỗi row) trên tập train. Loss chỉ đo khả năng lặp lại đúng token của dữ liệu train (lại chỉ 3.1% token), không nói model có gọi tool đúng thứ tự, đúng luật và để database ở đúng state trên task dev chưa thấy hay không; loss thấp cũng có thể là học thuộc. Vì vậy nhóm không chọn hay đánh giá adapter theo loss mà theo pass^k ở bước 3.

## 3 · Base vs adapted trên cùng dev task / benchmark item IDs (k = 3)

60 dev task mỗi contract, temperature 0.7, cùng task IDs cho base và adapted (`results/compare.json`, `results/summary.md`). Mọi run đều `live`.

| | prompt | pass^k | tokens / solved |
|---|---|---|---|
| base (prompt tốt nhất) | few (4-shot) | 0.27 (0.2667) | 13283 |
| adapted | zero | 0.98 (0.9833) | 3415 |
| regression: contract còn lại (SQL) | base → adapted (cùng prompt few) | 0.17 → 0.23 (0.1667 → 0.2333, Δ +0.0666) | |

Base zero-shot (tool): pass^k 0.07, 16631 tokens / solved. Prompt tok/call: base few 1920, adapted zero 1056.

Kết luận: Trên contract A (tool-call), adapter với prompt zero thắng rõ prompt tốt nhất của base (few-shot 4 ví dụ): pass^k 0.27 → 0.98 trên cùng 60 dev task, k = 3. Adapter còn rẻ hơn: prompt mỗi call 1056 token thay vì 1920 (không cần ví dụ trong prompt) và tokens / solved 13283 → 3415, vì base vừa tốn prompt dài vừa hỏng nhiều lượt. Cái phải trả: 11.6 phút train trên T4, một adapter phải lưu và export, và adapter chỉ đúng cho bộ tool, luật và schema này (đổi contract là phải train lại). Regression trên contract B (SQL, không train) không bị tụt mà tăng nhẹ 0.17 → 0.23; định dạng SQL đúng một khối ```` ```sql ```` tăng từ 0.68 lên 0.97, nên phần tăng có thể đến từ việc trả lời gọn đúng format hơn là viết SQL giỏi hơn (nhóm chưa kiểm chứng). Với 60 task, chênh 0.07 ở SQL chỉ là vài task, nên nhóm chỉ kết luận "không thấy regression", không kết luận "adapter làm SQL tốt hơn".

## 4 · Export
30 dev task tool đầu tiên (`--limit 30`), k = 3, prompt zero; template có trong GGUF: true, cùng task IDs: true (`results/export.json`).

| file | MB | pass^k |
|---|---|---|
| trước export (HF, cùng 30 task) | — | 1.00 |
| n21-f16.gguf | 1198.2 | 1.00 |
| n21-Q8_0.gguf | 639.4 | 1.00 |
| n21-Q4_K_M.gguf | 396.7 | 0.93 (0.9333) |

Ghi chú đo: GGUF được serve bằng llama.cpp b12977 (bản CUDA) trên T4 với `-ngl 99`. Nhóm sửa `steps/4_export.py` và `labkit/export.py` để llama-server dùng GPU (bản gốc truyền `-ngl 0` nên serve trên CPU, rất chậm); cách chấm, task và k không đổi.
Chat template có nằm trong GGUF (4168 ký tự, llama-server chạy `--jinja` dùng chính bản này). f16 và Q8_0 giữ nguyên pass^k 1.00 như trước export trên cùng 30 task; Q4_K_M (nhỏ hơn f16 khoảng 3 lần) tụt xuống 0.93 vì 2 task (A-0084, A-0188) chỉ PASS 2/3 lượt (pass^1 vẫn 0.98). Nếu cần an toàn thì nên dùng Q8_0; Q4_K_M đổi một chút độ ổn định lấy dung lượng. Không so tokens / solved giữa hai dòng này: số 3415 của bản HF tính trên cả 60 task, còn GGUF (2986) chỉ trên 30 task; prompt mỗi call gần như bằng nhau (1033 với GGUF, 1056 với HF; llama-server render template hơi khác).

## 5 · Điều chúng tôi chưa chắc
Ghi chú đo: bước 3 chạy với `--batch 4` (batch mặc định 16 bị CUDA OOM trên T4); bước 4 chỉ chạy lại 30 / 60 dev task.
- **Cỡ mẫu nhỏ:** 60 dev task mỗi contract, k = 3, sampling temperature 0.7; một task đổi kết quả là pass^k đổi khoảng 0.017. Chênh lệch nhỏ (regression SQL +0.07, Q4_K_M −0.07 trên 30 task) có thể chỉ là nhiễu; chênh 0.27 → 0.98 ở tool thì quá lớn để là nhiễu.
- **Một lần train, một seed (21), một config** (r=16, lr 2e-4); không biết kết quả dao động thế nào nếu train lại hay đổi rank / lr.
- **Dev cùng phân phối với train:** task dev khác `task_id` (split theo task, script `assert`), nhưng đều sinh từ cùng một thế giới LogiX synthetic, cùng kiểu câu và luật; 0.98 nói adapter làm tốt trên task giống train, chưa nói được về yêu cầu thật hoặc cách diễn đạt khác.
- **Checker là giới hạn trên:** PASS chỉ đúng bằng checker (v3) chấm đúng; lỗi mà checker không bắt được thì không hiện trong số.
- **Export chỉ đo 30 / 60 task**, trên backend khác (llama.cpp trên GPU so với transformers fp32), nên khác biệt sau export là của cả quantize lẫn backend, không tách riêng được.
