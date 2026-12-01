# S1 · Tối ưu pipeline trên một GPU (Tesla T4)

Raw benchmark: [`results/s1/`](../../results/s1/) · lượt export: [`results/s1.json`](../../results/s1.json) (tag `amp`). Mỗi tag có commit riêng; `pipeline_sha` trong từng `bench_<tag>.json` khớp với `lab/s1/pipeline.py` của commit đó.

## Baseline (tag `baseline`)

| | Giá trị |
|---|---|
| Train | 844 img/s · epoch 11.9 s · loss_tail_mean 1.898 |
| Infer | 1537 img/s · p50 3.98 ms · p95 5.32 ms |
| Cold start | 0.3 s |
| Agreement | 1.000 |

Baseline được đo **2 lần** (cùng code): lần 1 train 721 / infer 1704 img/s (profile: chờ dữ liệu 6.29 ms, tính 17.49 ms); lần 2 train 844 / infer 1537 img/s. Lần 2 là file `bench_baseline.json` hiện tại nên được dùng làm mốc. Chênh lệch khoảng 10–17% giữa hai lần cho thấy độ dao động khi đo trên Colab; các cải thiện dưới đây lớn hơn nhiều mức dao động này.

## Chẩn đoán trước khi sửa (từ profile baseline)

- Mỗi bước train (lần 2): chờ dữ liệu 5.77 ms, chuyển + tính 16.55 ms. Thời gian tính lớn hơn khoảng 2.9 lần thời gian chờ dữ liệu.
- Nút thắt của train: Batch size nhỏ (16) khiến GPU chưa được khai thác hết công suất. GPU chỉ bận khoảng 7 ms/bước trong khi CPU mất khoảng 24–25 ms (bảng profile, dòng `ProfilerStep*`: CUDA time avg ~6.9–7.4 ms, CPU time avg ~24.1–25.6 ms). Ngoài ra, việc gọi `.item()` gây đồng bộ CPU-GPU, làm CPU phải chờ GPU hoàn thành phép tính. Pipeline sử dụng FP32 (kernel `volta_sgemm`) nên chưa tận dụng được Tensor Cores thông qua mixed precision (FP16) trên Tesla T4.
- Nút thắt của inference: Preprocessing trên CPU, đặc biệt là resize ảnh bằng PIL, làm chậm quá trình cung cấp dữ liệu cho GPU. Cấu hình `NUM_WORKERS = 0` khiến việc đọc và resize ảnh được thực hiện trên tiến trình chính. Vì vậy throughput thực tế chỉ đạt 1537 img/s, thấp hơn mức khoảng 4000 img/s của riêng phần tính toán (16 ảnh / 3.98 ms p50).
- Bằng chứng: `profile_baseline_summary.json` (data wait 5.77 ms, compute 16.55 ms); `bench_baseline.json` (train 844 img/s, infer 1537 img/s, batch 16, NUM_WORKERS 0, agreement 1.0).

## Các lượt tối ưu (mỗi lượt đổi một thứ)

| Tag | Đổi gì | Train img/s | Infer img/s | p95 | Loss tail | Agreement |
|---|---|---|---|---|---|---|
| baseline | – | 844 (1.00×) | 1537 (1.00×) | 5.32 ms | 1.898 | 1.000 |
| gpu-prep | tiền xử lý lên GPU | 877 (1.04×) | 4229 (2.75×) | 4.19 ms | 1.839 | 0.997 |
| batch | train 64, infer 256 | 1886 (2.24×) | 10074 (6.55×) | 23.67 ms | 1.652 | 0.996 |
| **amp** | fp16 autocast + channels_last | **2982 (3.53×)** | **24747 (16.10×)** | 8.49 ms | 1.695 | 0.999 |
| workers8 | NUM_WORKERS 0 → 8 | 2916 (3.46×) | 4035 (2.63×) | 25.53 ms | – | 0.999 |

### 1. `gpu-prep` · nút thắt: tiền xử lý trên CPU
Loader chỉ trả ảnh gốc `uint8` 32×32 (HWC); việc resize 32→64 (bilinear, làm tròn về 0–255 giống PIL) và normalize được làm trên GPU trong `forward` của model (`ParcelNet` kế thừa ResNet nên state_dict giống resnet18). Dữ liệu qua PCIe nhỏ hơn 16 lần (uint8 32×32 so với float32 64×64).
Kết quả: infer 1537 → 4229 img/s (**2.75×**), đúng như chẩn đoán inference bị chặn bởi dữ liệu. Train gần như không đổi (1.04×): xác nhận train không bị chặn chủ yếu bởi dữ liệu mà bởi batch nhỏ và đồng bộ.

### 2. `batch` · nút thắt: GPU rảnh vì batch 16
Train batch 16 → 64, infer batch 16 → 256. Train 2.24×, infer 6.55×.
Đánh đổi: **p95 tăng 4.19 → 23.67 ms** vì mỗi lần gọi GPU xử lý 256 ảnh: throughput tăng nhưng độ trễ mỗi batch tăng. Loss tail **tốt hơn** baseline (1.652 so với 1.898) dù chỉ 157 bước thay vì 625: gradient ước lượng trên batch lớn ổn định hơn.

### 3. `amp` · nút thắt: tính bằng fp32, chưa dùng tensor core
`torch.autocast(fp16)` + `GradScaler` cho train, autocast cho infer, model và input ở `channels_last`. Train 3.53×, infer **16.10×**, và p95 giảm 23.67 → 8.49 ms so với `batch`. Agreement 0.999, loss 1.695 (≤ 1.15 × 1.898 = 2.18). Đây là lượt được export.

## Một thay đổi không giúp ích: `workers8`

Đổi duy nhất `NUM_WORKERS = 0 → 8` trên code `amp`. Dự đoán trước khi đo: không nhanh hơn, có thể chậm hơn.
- Colab chỉ có **2 vCPU** (`nproc` = 2); PyTorch tự cảnh báo 8 worker là quá số gợi ý 2.
- Sau `gpu-prep`, dữ liệu đã là tensor `uint8` trong bộ nhớ, gần như không cần xử lý, nên thêm worker không gỡ nút thắt nào mà chỉ thêm chi phí khởi động process và truyền batch giữa các process.
- Kết quả: train 2982 → 2916 img/s (−2%); **infer 24747 → 4035 img/s (chậm khoảng 6 lần)**, p95 8.49 → 25.53 ms, cold start 0.2 → 0.6 s. Infer bị nặng nhất vì tập test chỉ 2000 ảnh = 8 batch: thời gian khởi động 8 worker lớn hơn cả thời gian GPU xử lý 8 batch; train có 157 batch nên chi phí khởi động được chia nhỏ.
- Sau khi đo, trả lại `NUM_WORKERS = 0` (commit "S1: revert to NUM_WORKERS=0, export amp").

## Con số dùng cho S2/S3
`results/s1.json`: X_gpu = 24,747 img/s (batch 256), p50 8.11 ms, p95 8.49 ms, T_cold = 0.20 s.
