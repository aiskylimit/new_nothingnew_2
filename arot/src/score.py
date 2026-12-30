"""Chấm một checkpoint (SmolLM gốc, SFT, DiSPaT)."""
import argparse

import common as C

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True, help="thư mục checkpoint, hoặc 'raw' cho SmolLM gốc")
p.add_argument("--dataset", required=True)
p.add_argument("--data_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--model", default="smol-360")
p.add_argument("--n_perm", type=int, default=21)
p.add_argument("--batch_size", type=int, default=32)
p.add_argument("--brief", action="store_true")
a = p.parse_args()
m = C.load_anollm(C.BASE_MODEL[a.model] if a.ckpt == "raw" else a.ckpt, a.dataset)
C.save_scores(m, a.dataset, a.data_dir, C.load_cost_embedding(a.model, C.device()), a.out, a.n_perm, a.batch_size, not a.brief)
