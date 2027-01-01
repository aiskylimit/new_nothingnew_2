"""Quick check of the GPUs and libraries before the long run."""

import importlib.metadata as m

import torch

names = ("torch", "vllm", "transformers", "trl", "accelerate", "deepspeed", "math-verify")
print(" ".join(f"{n}=={m.version(n)}" for n in names))
assert torch.cuda.device_count() > 0, "no GPU visible"
for i in range(torch.cuda.device_count()):
    q = torch.randn(2, 4, 128, 64, device=f"cuda:{i}", dtype=torch.bfloat16)
    out = torch.nn.functional.scaled_dot_product_attention(q, q, q, attn_mask=torch.ones(2, 1, 128, 128, dtype=torch.bool, device=q.device).tril())
    assert out.isfinite().all()
    print(f"GPU {i}: {torch.cuda.get_device_name(i)} ok")
