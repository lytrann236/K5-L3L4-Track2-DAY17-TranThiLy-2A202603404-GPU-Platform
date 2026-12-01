# S1 · Stack phần mềm và phần cứng (Colab, Tesla T4)

Nguồn: `python run.py check env` → [`results/env.json`](../../results/env.json), và `nvidia-smi`.

## Chuỗi các tầng (dưới lên trên)

```
┌───────────────────────────────────────────────┐
│ Code của em: lab/s1/pipeline.py (ResNet-18)    │
├───────────────────────────────────────────────┤
│ PyTorch 2.14.1+cu130   (Python 3.13.16)        │  framework
├───────────────────────────────────────────────┤
│ cuDNN 9.28 (92800)                             │  thư viện kernel cho conv, BN…
├───────────────────────────────────────────────┤
│ CUDA runtime 13.0 (đi kèm wheel torch +cu130)  │  thư viện CUDA trong user space
├───────────────────────────────────────────────┤
│ NVIDIA driver 580.82.07 (hỗ trợ tối đa CUDA 13.0) │  kernel module, nằm trong OS
├───────────────────────────────────────────────┤
│ Linux 6.6 (VM Colab)                           │  hệ điều hành
├───────────────────────────────────────────────┤
│ Tesla T4 · Turing · compute capability 7.5     │  phần cứng
│ (sm_75) · 15,360 MiB VRAM · tensor core fp16   │
└───────────────────────────────────────────────┘
```

| Tầng | Giá trị | Ghi chú |
|---|---|---|
| GPU | Tesla T4, `capability [7, 5]`, 15 GB | `sm_75`: kiến trúc quyết định mã máy (SASS) nào chạy được |
| Driver | 580.82.07 | "CUDA Version: 13.0" trong `nvidia-smi` là mức **tối đa** driver hỗ trợ, không phải bản đã cài |
| CUDA runtime | 13.0 (`torch_cuda`) | đi kèm wheel PyTorch; điều kiện: runtime ≤ mức driver hỗ trợ (13.0 ≤ 13.0) |
| cuDNN | 92800 = 9.28 | thư viện convolution mà PyTorch gọi |
| Framework | PyTorch 2.14.1+cu130 | `torch_hip None` → không dùng ROCm/AMD |

## Câu 1 · Wheel PyTorch build cho CUDA mới hơn mức driver hỗ trợ

Ví dụ cài wheel `+cu131` trên driver chỉ hỗ trợ tới CUDA 13.0. Khi khởi tạo CUDA, runtime gọi xuống driver và driver từ chối: PyTorch báo kiểu *"The NVIDIA driver on your system is too old"* / *"CUDA driver version is insufficient for CUDA runtime version"*, và `torch.cuda.is_available()` trả về `False` (model chạy CPU hoặc lỗi khi `.to("cuda")`).

Lỗi nằm ở **ranh giới giữa tầng CUDA runtime (trong wheel) và tầng driver**: runtime mới hơn khả năng của driver. Sửa: nâng driver, hoặc cài wheel build cho CUDA cũ hơn (ví dụ `+cu126`).

## Câu 2 · Image chỉ build cho `sm_90` chạy trên T4

`sm_90` là kiến trúc Hopper (H100). Mã máy biên dịch cho `sm_90` không chạy được trên GPU cũ hơn; nếu image cũng không kèm PTX cho kiến trúc thấp hơn thì driver không JIT được cho `sm_75`. Kết quả: PyTorch cảnh báo GPU *"with CUDA capability sm_75 is not compatible with the current PyTorch installation"*, và khi chạy kernel thì lỗi *"no kernel image is available for execution on the device"*.

Lỗi nằm ở **ranh giới giữa binary của framework/kernel (đã biên dịch) và tầng phần cứng** (compute capability). Driver và CUDA runtime có thể hoàn toàn đúng mà vẫn lỗi. Sửa: dùng image build cho nhiều kiến trúc (`TORCH_CUDA_ARCH_LIST` có `7.5`) hoặc kèm PTX.
