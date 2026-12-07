# LAB 21 · Nhóm

Tên nhóm: Nhom2Nguoi · Lớp: L3B · Repo: K5-L3B-Track3-Day21-Nhom2Nguoi-LoRASFT

| STT | Họ và tên | MSSV | Vai trò | Đã nộp link LMS |
|---|---|---|---|---|
| 1 | Đoàn Sỹ Hưng (trưởng nhóm) | 2A202603990 | Chạy pipeline: train, so sánh, export (CP1–CP4) | [có / chưa] |
| 2 | Phạm Thanh An | 2A202603913 | Phân tích kết quả, báo cáo, kiểm tra bài nộp | [có / chưa] |

# Cá nhân

Mỗi thành viên có một mục, đặt tên theo mẫu `## HoVaTen-MSSV` (không dấu).

## DoanSyHung-2A202603990

- Checkpoint đã làm: CP1 / CP2 / CP3 / CP4 (phần chạy)
- Đã làm gì: Tạo repo nhóm và chạy cả bốn bước trên Colab T4: mask audit, train LoRA (1040 row, 11.9 phút), so sánh base vs adapted trên 60 dev task (k = 3) và export GGUF f16 / Q8_0 / Q4_K_M. Xử lý lỗi khi chạy: CUDA OOM ở bước 3 (giảm `--batch 4`) và llama-server chạy trên CPU ở bước 4 (sửa script để serve trên GPU). Đưa `results/` về repo.
- Đóng góp: 50%

## PhamThanhAn-2A202603913

- Checkpoint đã làm: CP1 / CP3 / CP4 (phần phân tích)
- Đã làm gì: Đọc mask audit và viết nhận xét (vì sao tool result bị loại khỏi loss, vì sao mỗi quyết định là một row). Đối chiếu số trong REPORT với `results/`, viết kết luận so sánh, regression, export và mục giới hạn của phép đo. Upload adapter và GGUF lấy link, chạy `verify.py` trước khi nộp.
- Đóng góp: 50%
