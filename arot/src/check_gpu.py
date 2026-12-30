"""Thử tính trên từng GPU sẽ dùng: python check_gpu.py <số GPU theo nvidia-smi>. CUDA_VISIBLE_DEVICES đã đặt sẵn đúng GPU đó."""
import sys

import torch

if not torch.cuda.is_available():
    sys.exit(f"ERROR: PyTorch khong thay GPU {sys.argv[1]}. Xem lai so GPU o dau project_commands.sh")
x = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite(x @ x).all()
print(f"GPU {sys.argv[1]}: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, con trong {torch.cuda.mem_get_info()[0] / 1e9:.0f} GB")
