# S1 · Tối ưu pipeline trên một GPU (Tesla T4)

## Baseline (tag `baseline`)

| | Giá trị |
|---|---|
| Train | 720.55 img/s · epoch 13.88 s |
| Infer | 1703.79 img/s · p50 3.45 ms · p95 4.05 ms |
| Cold start | 0.198 s |
| Agreement | 1.0 |

## Chẩn đoán trước khi sửa (từ profile baseline)

- Mỗi bước train: chờ dữ liệu 6.29 ms, tính toán 17.49 ms. Thời gian tính toán lớn hơn khoảng 2.78 lần thời gian chờ dữ liệu.
- Nút thắt của train: Batch size nhỏ (16) khiến GPU chưa được khai thác hết công suất. GPU chỉ bận khoảng 7 ms/bước trong khi CPU mất khoảng 25 ms (bảng profile, dòng `ProfilerStep*`: CUDA time avg 7.377 ms, CPU time avg 25.605 ms). Ngoài ra, việc gọi `.item()` gây đồng bộ CPU-GPU, làm CPU phải chờ GPU hoàn thành phép tính. Pipeline sử dụng FP32 nên chưa tận dụng được Tensor Cores thông qua mixed precision (FP16) trên Tesla T4.
- Nút thắt của inference: Preprocessing trên CPU, đặc biệt là resize ảnh, làm chậm quá trình cung cấp dữ liệu cho GPU. Cấu hình `NUM_WORKERS = 0` khiến việc đọc và resize ảnh được thực hiện trên tiến trình chính, không có worker subprocess để xử lý song song. Vì vậy, throughput thực tế chỉ đạt 1703.79 img/s, thấp hơn mức khoảng 4600 img/s của riêng phần tính toán (16 ảnh / 3.45 ms p50 ≈ 4638 img/s).
- Bằng chứng: `profile_baseline_summary.json` ghi nhận data wait 6.29 ms và compute 17.49 ms. `bench_baseline.json` ghi nhận train 720.55 img/s, inference 1703.79 img/s, batch size 16 và NUM_WORKERS = 0. Agreement đạt 1.0.

## Các lượt tối ưu

<!-- mỗi lượt: tag · đã đổi gì · vì sao (nút thắt nào) · số đo trước/sau · kết luận -->

## Một thay đổi không giúp ích

...