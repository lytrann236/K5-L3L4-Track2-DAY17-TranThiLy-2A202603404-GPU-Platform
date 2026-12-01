# S2 · Findings (n_workers = 8, MacBook M2)

## 1. Dự đoán vs đo
Speed-up so với chạy tuần tự, 8 workers (`results/s2/matrix.json`). Dự đoán đã commit trước khi đo (`submission/s2/predictions.yaml`).

| Workload | Threads (đoán → đo) | Processes (đoán → đo) | Async (đoán → đo) |
|---|---|---|---|
| W1 · Route cost (Python thuần) | 1.0 → 1.03 | 6.0 → 3.43 | 1.0 → 1.02 |
| W2 · Checksum (hashlib, C) | 5.0 → 5.62 | 6.0 → 3.30 | 1.0 → 1.03 |
| W3 · Remote call (IO 60 ms) | 6.0 → 7.82 | 1.2 → 6.56 | 8.0 → 7.76 |

### Giải thích các ô sai
- **W1 · processes (6.0 → 3.43):** mỗi process có GIL riêng nên chạy song song thật, nhưng M2 chỉ có 4 lõi hiệu năng cao (P), 4 lõi còn lại là lõi tiết kiệm điện (E) chậm hơn; thêm vào đó mỗi process phải khởi động bằng `spawn` (import lại Python và module). Vì vậy 8 process không cho 8 lần, mà chỉ khoảng 3.4 lần.
- **W2 · processes (6.0 → 3.30) thấp hơn threads (5.62):** task chỉ là bộ số nguyên và khối 1 MB được tạo lại trong từng process khi import, nên gần như không có dữ liệu lớn truyền qua lại. Chi phí chính là khởi động 8 process bằng spawn, so với tổng thời gian chỉ khoảng 1 s. Threads không phải trả chi phí này, và `hashlib` nhả GIL khi băm dữ liệu lớn nên threads chạy song song thật.
- **W3 · threads (6.0 → 7.82):** khi thread chờ socket, GIL được nhả; 8 thread chờ 60 ms cùng lúc nên gần đạt mức trần 8.
- **W3 · processes (1.2 → 6.56):** mình đánh giá quá cao chi phí khởi động process. Tổng thời gian chờ tuần tự khoảng 6 s, nên chi phí spawn (dưới 1 s) chỉ chiếm phần nhỏ; 8 process vẫn chờ mạng song song.

Các ô còn lại sát dự đoán: W1 threads/async và W2 async khoảng 1 lần (GIL, hoặc không có IO để async nhường); W3 async 7.76 lần, bị giới hạn bởi Semaphore(8) nên không vượt 8.

## 2. Amdahl · W1, processes
`S(n) = 1 / (s + (1 − s)/n)`  →  `s = (n/S − 1) / (n − 1)` (`results/s2/scale_w1_processes.json`)

| n | S đo được | Efficiency | s từ điểm đo |
|---|---|---|---|
| 1 | 1.00 | 100% | – |
| 2 | 1.87 | 94% | 0.070 |
| 4 | 3.32 | 83% | 0.068 |
| 8 | 3.76 | 47% | 0.161 |

- Với n = 2 và 4, s ổn định khoảng **0.07**: khoảng 7% thời gian không song song được (spawn process, chia việc, gom kết quả). Theo Amdahl, speed-up tối đa khoảng 1/0.07 ≈ 14 lần.
- Fit bình phương tối thiểu cả 4 điểm cho s ≈ 0.14, nhưng fit lệch (dự đoán 2.8 lần ở n = 4 và 4.0 lần ở n = 8, đo được 3.32 và 3.76).
- Từ n = 4 lên 8 chỉ tăng từ 3.32 lên 3.76: 4 process thêm vào chạy trên lõi E chậm hơn. Amdahl giả định mọi lõi như nhau nên không mô tả được bước gãy này. Kết luận: với tác vụ Python thuần trên máy này, khoảng 4 process là điểm hợp lý.

## 3. Shard (`results/s2/shard.json`)
Sau khi sửa: 6,000 kiện / 4 process, rank 0–3 = 1535 / 1474 / 1464 / 1527, duplicates 0, missing 0, imbalance **1.02×**.

- **Lỗi 1 · mất/trùng kiện:** `shard_of` dùng `hash(key)`. Với `str`, `hash()` có muối ngẫu nhiên riêng cho mỗi process (PYTHONHASHSEED), nên các worker spawn tính ra shard khác nhau cho cùng một kiện: kiện bị nhận hai lần hoặc không ai nhận. Lỗi chỉ xuất hiện khi các process không chung bộ nhớ. Sửa: dùng `zlib.crc32(key.encode())`, cho cùng kết quả ở mọi process.
- **Lỗi 2 · lệch tải:** `shard_key` chỉ lấy mã kho (`HCM`, …). Số kho ít và kho lớn có nhiều kiện hơn hẳn, nên một worker gánh gần hết. Sửa: dùng nguyên mã kiện làm khóa (duy nhất cho mỗi kiện), nên tải phân bố đều.

## 4. Policy CPU vs Queue
Cùng trace seed 1464, cold start 0.20 s lấy từ `results/s1.json` (`results/s2/autoscale_*_sim.json`).

| | CPU | Queue |
|---|---|---|
| p95 wait | 135 s | 0 s |
| Tỉ lệ vượt SLO 2 s | 90% | 0% |
| Worker-seconds | 220 | 450 |
| Late task-seconds | 111,807 | 0 |
| **Cost** = worker-s + 0.2 × late | **22,581** | **450** |

- **CPU không bao giờ scale:** việc là IO-bound, worker bận 100% cũng chỉ dùng khoảng 15% CPU, thấp hơn ngưỡng 60%, nên policy giữ 1 worker trong khi hàng đợi lên hơn 1,100 việc và kéo dài đến t = 219 s.
- **Queue** tính nhu cầu = số việc vừa phục vụ + backlog cần xả trong 2 s, nhân headroom 1.2, chia cho capacity của một worker. Worker đang khởi động được tính vào tổng nên không bị thêm hai lần. Scale-down chỉ xuống mức cao nhất của 15 s gần nhất để tránh trả cold start lần nữa.
- Queue tốn gấp khoảng 2 lần worker-seconds nhưng tổng cost thấp hơn khoảng **50 lần**, vì chi phí chờ quá SLO của CPU rất lớn.
- **Kết luận:** với workload IO-bound, CPU không phản ánh nhu cầu; độ dài hàng đợi là tín hiệu scale đúng. Với cold start thật lớn hơn (10–40 s), headroom và việc không scale-down vội càng quan trọng.