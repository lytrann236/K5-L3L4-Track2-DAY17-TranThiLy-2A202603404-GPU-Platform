# S3 · Thiết kế scale: phân loại kiện hàng LogiX-VN cho 100 trạm

> Ghi chú minh bạch: bản này được soạn với sự hỗ trợ của Claude (AI) từ số đo S1/S2 của em; em đã đọc lại và chịu trách nhiệm giải thích các con số. Số liệu máy kiểm nằm trong [`design.yaml`](design.yaml), manifest trong [`manifests/`](manifests/).

## 1. Ứng dụng và tải

**Ai dùng, request đi qua đâu.** Mỗi băng chuyền ở trạm phân loại có một camera chụp từng kiện. Ảnh crop 32×32 được gửi lên cụm, model ResNet-18 (chính là pipeline `amp` ở S1) trả về loại kiện, và cần gạt cách camera khoảng 1 m đẩy kiện vào đúng máng.

```
camera ──▶ ingest-preprocess (CPU) ──▶ classifier (GPU T4) ──▶ kết quả ──▶ cần gạt
               │ hàng đợi Redis                                   │
               └────────── quá 200 ms / không chắc ──────────────▶ máng kiểm tra thủ công
```

**Giả định tải** (là giả định, không phải số đo):

| | Giá trị | Vì sao |
|---|---|---|
| Hiện tại | 1 trạm thử nghiệm | ứng dụng đang chạy cho một điểm |
| Mục tiêu 100× | 100 trạm × 2 băng chuyền | mở rộng toàn mạng lưới |
| Tốc độ mỗi băng chuyền | 4 kiện/s lúc cao điểm | băng chuyền 2 m/s, mỗi kiện cách nhau khoảng 0.5 m |
| **λ peak** | **800 request/s** | 100 × 2 × 4 |
| Peak / trung bình | 3 | phần lớn kiện được phân loại trong khung 17:00–22:00, trước chuyến xe đêm |
| **SLO p95** | **200 ms** | cần gạt cách camera 1 m ở 2 m/s → 500 ms; dành 300 ms cho mạng và cơ cấu chấp hành |

**Nếu giả định sai.** Nếu cao điểm gấp 3 lần dự kiến (2,400 rps): tầng CPU cần ⌈2400/140⌉ = 18 replica, tầng GPU vẫn 1 T4 (dùng 67%). Nếu SLO chặt hơn, ví dụ 50 ms: phải giảm batch và thời gian chờ gom batch, X mỗi GPU giảm, và lúc đó mới cần thêm GPU sớm hơn.

## 2. Nút thắt

| Bước | Loại | Bằng chứng |
|---|---|---|
| Nhận ảnh, giải mã, crop | **CPU** (Python) | S2: W1 Python thuần chỉ tăng tốc bằng **process**; S(4) = 3.32, S(8) = 3.76, efficiency còn 47% ở n = 8 → mỗi pod dùng 4 process |
| Phân loại | **GPU** | S1: sau khi đưa tiền xử lý lên GPU, tăng batch và fp16, X_gpu = **24,747 img/s**, p95 = 8.5 ms |
| Chờ hàng đợi | **IO** | S2: worker IO-bound chỉ dùng ~15% CPU, nên policy CPU không scale (p95 chờ **135 s**), policy queue thì **0 s** |

Ở S1, nút thắt ban đầu là tiền xử lý trên CPU (PIL, `num_workers = 0`), không phải GPU. Thiết kế giữ bài học đó: camera gửi `uint8` 32×32, việc phóng to và chuẩn hóa nằm trong model trên GPU.

## 3. Sizing

Công thức: `replicas = ⌈λ·share / (X·ρ)⌉`, `L = λ·W`.

| Tầng | X / replica | ρ | Replica peak | Replica min | W | L = λW |
|---|---|---|---|---|---|---|
| ingest-preprocess | 200 rps | 0.7 | ⌈800 / 140⌉ = **6** | 2 | 25 ms | **20** |
| classifier | 6,000 rps | 0.6 | ⌈800 / 3600⌉ = **1** | 1 | 20 ms | **16** |

- **X của tầng CPU:** giả định 1 process giải mã + crop khoảng 60 ảnh/s; 4 process × S(4)/4 lấy từ đường scaling S2 → khoảng 200 rps.
- **X của tầng GPU:** S1 đo 24,747 img/s ở batch 256, nhưng gom đủ 256 ảnh ở 800 rps mất hơn 300 ms, vượt SLO. Giới hạn batch ≤ 32 và chờ gom ≤ 10 ms, nên giảm X còn khoảng ¼ → 6,000 rps (ước lượng, cần đo lại ở batch 32).
- **Headroom cold start:** model chỉ mất T_cold = **0.20 s** (S1), nhưng cả pod GPU mất khoảng 60 s (kéo image, khởi tạo CUDA). λ·T_cold = 800 × 60 = **48,000 kiện** sẽ dồn nếu scale từ 0 → tầng GPU **không bao giờ scale về 0**, giữ tối thiểu 1. Tầng CPU khởi động ~8 s → 800 × 8 = 6,400 kiện, nên giữ tối thiểu 2 replica và scale theo hàng đợi trước khi dồn.
- **VRAM:** ResNet-18 có khoảng 11.7 triệu tham số, ở fp16 khoảng 23 MB; activation của batch 32 ảnh 64×64 chỉ vài trăm MB. Một T4 15 GB dư rất nhiều.

## 4. Kiến trúc

| Tầng | Loại Kubernetes | Scale theo | Vì sao không dùng CPU |
|---|---|---|---|
| ingest-preprocess | Deployment + KEDA ScaledObject | độ dài hàng đợi Redis (mục tiêu 20 việc/replica ≈ L) | S2 cho thấy CPU không phản ánh việc đang chờ; hàng đợi đo trực tiếp nhu cầu |
| classifier | Deployment + Service + PDB | concurrency (số request đang xử lý), thực tế giữ cố định 1 | GPU bị giới hạn bởi batch và độ trễ, không phải %CPU của pod |

Scale-down của tầng CPU có `cooldownPeriod: 60` s, đúng bài học từ policy queue ở S2: hạ quá vội thì phải trả cold start lần nữa.

## 5. GPU

- **Loại và số lượng:** 1 × T4. Cùng loại GPU đã đo ở S1, có tensor core fp16 mà pipeline `amp` dùng.
- **Chia sẻ:** ở peak chỉ dùng khoảng 22% một T4 → **time-slicing**. T4 không hỗ trợ MIG; MPS cũng được nhưng time-slicing đơn giản hơn khi mỗi workload nhỏ. Một GPU dedicated cho 22% tải là lãng phí.
- **Nhiều team:** đội data dùng chung T4 cho job huấn luyện lại ban đêm (22:00–06:00, sau cao điểm). Dùng **Kueue**: ClusterQueue cho namespace `logix` được đảm bảo 1 GPU; job huấn luyện ở hàng đợi riêng, chỉ mượn GPU khi tầng phục vụ không cần, và bị đẩy ra trước nếu phục vụ cần lại.
- **Điểm hòa vốn khi cần GPU thứ 2:** khi λ > X·ρ = 3,600 rps, tức khoảng **4.5 lần** tải hiện tại (khoảng 450 trạm). Trước mức đó, thêm GPU chỉ để dự phòng.

## 6. Manifest

- [`manifests/classifier.yaml`](manifests/classifier.yaml): Deployment 1 GPU (`nvidia.com/gpu: 1`), startupProbe cho 60 s cold start, **readinessProbe `/ready` chỉ trả 200 khi đã load trọng số và chạy xong một batch khởi động**; Service; PodDisruptionBudget `minAvailable: 1`.
- [`manifests/ingest-preprocess.yaml`](manifests/ingest-preprocess.yaml): Deployment 4 worker process mỗi pod; KEDA ScaledObject theo độ dài list Redis, min 2, max 12.

## 7. Khi nó hỏng

| Tình huống | Phát hiện | Phản ứng |
|---|---|---|
| Băng chuyền chạy lại sau khi kẹt, xả một đợt kiện dồn | độ dài hàng đợi > 2 × L bình thường trong 10 s, hoặc p95 > 200 ms | KEDA scale tầng CPU theo hàng đợi; kiện không kịp 200 ms đi máng kiểm tra thủ công, không đi nhầm máng |
| Bao bì hoặc ánh sáng mới ở một trạm làm model không chắc (data drift) | tỉ lệ dự đoán có softmax lớn nhất < 0.5 của trạm đó > 10% trong 15 phút | kiện không chắc đi máng thủ công; cảnh báo trạm; thu ảnh để huấn luyện lại |
| Mất node T4 (spot bị thu hồi, lỗi driver/Xid) | số replica ready của classifier = 0, readinessProbe hỏng, hoặc tỉ lệ 5xx > 1% | Deployment dự phòng chạy model fp32 trên CPU với tốc độ thấp trong ~60 s chờ pod GPU mới; nếu cả hai hỏng, trạm chuyển hết sang máng thủ công |
| Camera gửi ảnh đen hoặc hỏng | tỉ lệ lỗi giải mã hoặc ảnh gần như không đổi của trạm > 5% | đánh dấu trạm suy giảm, chuyển kiện sang kiểm tra thủ công, gọi bảo trì |

Điểm chung: sai thì đưa kiện về máng thủ công (chậm nhưng đúng), không bao giờ đoán bừa vào máng sai.

## 8. Chi phí

| | Giá trị |
|---|---|
| Giá GPU | 0.526 USD/giờ (AWS g4dn.xlarge, 1 × T4, on-demand; giả định) |
| GPU-giờ/ngày tối thiểu | 24 (1 replica luôn chạy) |
| GPU-giờ/ngày peak | 24 (peak vẫn chỉ cần 0.22 của một T4) |
| Chi phí GPU/ngày | 24 × 0.526 = **12.6 USD** |
| Request/ngày | 800 / 3 × 86,400 ≈ **23 triệu** |
| **USD / 1,000 request** | 12.6 / 23,040 ≈ **0.00055** (chỉ tính GPU) |

**Phương án rẻ hơn và cái giá phải trả:**
- **Spot T4** rẻ hơn nhiều so với on-demand, nhưng có thể bị thu hồi bất kỳ lúc nào → phải có fallback CPU và chấp nhận vài chục giây chạy chậm, nhiều kiện vào máng thủ công.
- **Time-slicing chia GPU với job huấn luyện ban đêm:** chia đôi chi phí T4 cho hai đội, đổi lại phải quản lý quota bằng Kueue và chấp nhận rủi ro tranh chấp nếu job huấn luyện chạy lấn sang giờ cao điểm.
