"""Kiểm tra công thức trên server, vài giây. Tự chạy trong project_commands.sh."""
import json
import random
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

import common as C
import official
import otsp_weights as W
from losses import arot_loss, cost_rows
from SFT.anollm import AnoLLM

torch.manual_seed(0)
V, N, beta = 50, 8, 0.5
emb, y, z = F.normalize(torch.randn(V, 16), dim=-1), torch.randint(0, V, (N,)), torch.randn(N, V)
cost = cost_rows(y, emb)
full = torch.tensor([[0.0 if u == v else 0.5 + 0.25 * (1 - float(emb[u] @ emb[v])) for v in range(V)] for u in y.tolist()])
assert torch.allclose(cost, full, atol=1e-5), "chi phí (5) sai"

# PDF, mục "Role of S": ngay đầu vòng, gradient phải bằng SFT
a = z.clone().requires_grad_()
lp = F.log_softmax(a, -1)
val, v = arot_loss(lp, lp.detach(), y, cost, beta)
assert (v == y).all()
nll = -lp.gather(1, y[:, None]).mean()
ga, gb, cos = C.grad_pair(val.mean(), nll, [a])
assert abs(ga / gb - 1) < 1e-4 and cos > 0.9999, "gradient đầu vòng khác SFT"
val.mean().backward()
b = z.clone().requires_grad_()
F.cross_entropy(b, y).backward()
assert torch.allclose(a.grad, b.grad, atol=1e-6)

# Khi đã lệch xa đối thủ, OT phải can thiệp; và bản gốc = bản sửa trừ KL(đối thủ || model)
far = z.clone()
far[torch.arange(N), y] += 12
lp, lq = F.log_softmax(far, -1), F.log_softmax(z, -1)
val, v = arot_loss(lp, lq, y, cost, beta)
assert (v != y).all(), "OT không can thiệp"
assert torch.allclose(arot_loss(lp, lq, y, cost, beta, True)[0] - val, -(lq.exp() * (lq - lp)).sum(-1), atol=1e-4)

# AROT có trọng số: bước chuyển của evidence.py
from evidence import move_target, push_loss  # noqa: E402
g_ = torch.Generator().manual_seed(1)
e_ = torch.nn.functional.normalize(torch.randn(200, 16, generator=g_), dim=1)
pk_, cn_ = (2 * torch.randn(5, 200, generator=g_)).softmax(1), torch.zeros(5, 200)
cn_[:, :6] = 8 * torch.rand(5, 6, generator=g_)
n_ = cn_.sum(1)
Q_, out_, in_ = move_target(pk_, cn_, n_, 3.0, e_)
P_ = (cn_ + 3 * pk_) / (n_ + 3)[:, None]
assert torch.allclose(Q_.sum(1), torch.ones(5), atol=1e-5) and torch.allclose(out_.sum(1), in_.sum(1), atol=1e-5), "chuyển đi phải bằng nhận về"
assert ((Q_ - pk_) * (P_ - Q_) >= -1e-9).all(), "chuyển quá đích"
assert move_target(pk_, 0 * cn_, 0 * n_, 3.0, e_)[1].sum() < 1e-6, "không có bằng chứng mà vẫn đẩy"
assert push_loss(Q_.clamp(min=1e-30).log(), pk_.log(), (cn_, n_), 3.0, e_)[0].abs().max() < 1e-5, "đã chuyển đủ mà vẫn còn lực"



def tiny(vocab, seed):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4))


# DiSPaT: cắt đệm và ghi thêm số đo không được làm đổi loss của họ
new, old = tiny(V, 1), tiny(V, 2)


def batch(seed):
    torch.manual_seed(seed)
    ids, att = torch.randint(0, V, (3, 40)), torch.zeros(3, 40, dtype=torch.long)
    for i, n in enumerate((5, 9, 12)):
        att[i, :n] = 1
    return {"input_ids": ids, "attention_mask": att}


tmp = Path(tempfile.mkdtemp())
ref, ours = official.load_script(official.SCRIPT["dispat"]), official.load_script(official.SCRIPT["dispat"])
official.instrument_dispat(ours, C.Log(tmp / "d.jsonl"), dict(steps=1, bs=3), lambda *x: {}, None, None, [], {})
r1 = ref.spin_loss(new, old, batch(3), batch(4), 0.1, 0.02, "cpu", "kl")
r2 = ours.spin_loss(new, old, batch(3), batch(4), 0.1, 0.02, "cpu", "kl")
assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(r1, r2)), "phần ghi log làm đổi loss DiSPaT"
official.MAX_TOKENS = 13  # ép tính từng hàng một: giá trị và gradient phải không đổi
grads = []
for fn in (ref.get_batch_logps, official.trimmed(ref.get_batch_logps)):
    new.zero_grad()
    fn(new, batch(3)["input_ids"], batch(3)["attention_mask"], True).square().sum().backward()
    grads.append([w.grad.clone() for w in new.parameters()])
assert all(torch.allclose(p, q, atol=1e-5) for p, q in zip(*grads)), "chia nhỏ batch làm đổi gradient"
new.zero_grad()
rec = [json.loads(s) for s in open(tmp / "d.jsonl")]
assert "g_cos" in rec[-1] and "fake_active" in rec[-1]

# OT self-play: đầu vòng hàng giả phải có gradient theo w (DiSPaT thì không); đẩy đủ xa thì dừng; ghi log không làm đổi loss
def weights(v):
    return lambda n, new=True: torch.tensor(v[:n])


same = tiny(V, 2)
same.load_state_dict(old.state_dict())


def fake_grad(fn, cur):
    """gradient chỉ từ hàng giả: hiệu của gradient đủ và gradient khi hàng giả bị ngắt"""
    m2 = types.SimpleNamespace(**{k: getattr(ref, k) for k in ("get_batch_logps", "f_star_conjugate")})
    leaf = []

    def logps(model, ids, att, requires_grad=False):
        x = ref.get_batch_logps(model, ids, att, False).detach().requires_grad_(requires_grad)
        leaf.append(x)
        return x
    m2.get_batch_logps = logps
    fn(m2)(cur, old, batch(3), batch(4), 0.1, 0.02, "cpu", "kl")[0].backward()
    return leaf[2].grad


g = fake_grad(lambda q: official.otsp_loss(q, weights([0.0, 1.0, 3.0]), 0.1), same)
assert g[0] == 0 and (g[1:] > 0).all(), "OT self-play: gradient hàng giả sai ở đầu vòng"
assert official.floor(torch.tensor([-0.5, 0.0, -0.05]), torch.tensor([0.1, 0.1, 0.1])).tolist() == torch.tensor([-0.1, 0.0, -0.05]).tolist()
plain, logged = (official.load_script(official.SCRIPT["dispat"]) for _ in range(2))
official.instrument_dispat(logged, C.Log(tmp / "o.jsonl"), dict(steps=1, bs=3), lambda *x: {}, None, None, [], {}, None, (weights([0.5, 1.0, 1.5]), 0.1))
q1 = official.otsp_loss(plain, weights([0.5, 1.0, 1.5]), 0.1)(new, old, batch(3), batch(4), 0.1, 0.02, "cpu", "kl")[0]
assert torch.allclose(q1, logged.spin_loss(new, old, batch(3), batch(4), 0.1, 0.02, "cpu", "kl")[0], atol=1e-5), "phần ghi log làm đổi loss OT self-play"

# OT phải cho ô sai trọng số lớn, ô giống thật trọng số nhỏ
gen = torch.Generator().manual_seed(0)
base = torch.randn(1, 24, generator=gen) * 3
real, fake = (base + torch.randn(200, 24, generator=gen) @ torch.diag(torch.linspace(2, 0.1, 24)) for _ in range(2))
fake[:60] = -fake[:60] + torch.randn(60, 24, generator=gen)
e, cr, cf = W.cell_error(real, fake)
assert e[:60].mean() > 2 * e[60:].mean() and e.min() >= 0, f"OT không tìm ra ô sai: {e[:60].mean():.2f} {e[60:].mean():.2f}"

# Điểm của ta phải trùng decision_function của code gốc khi cùng thứ tự cột
tok = AutoTokenizer.from_pretrained(C.BASE_MODEL["smol-360"])
tok.pad_token = tok.eos_token
net = tiny(len(tok), 5).to(C.device(), torch.bfloat16).eval()
df = pd.DataFrame({"tuoi": [0.5, -1.2, 3.0], "nghe": ["giao vien", "x", None], "mo ta": ["mot hai ba bon", "nam", "sau bay tam"]})
E = F.normalize(net.get_input_embeddings().weight.detach().float(), dim=-1)
for text in ([], ["mo ta"]):
    m = types.SimpleNamespace(model=net, tokenizer=tok, textual_columns=text, max_length_dict={}, no_random_permutation=False)
    got = C.score(m, df, E, 4, 2)
    random.seed(C.PERM_SEED)
    want = AnoLLM.decision_function(m, df, n_permutations=4, batch_size=2)
    assert np.allclose(got["nll_official"], want, rtol=2e-3), "điểm NLL khác code gốc"
    assert np.allclose(got["nll"], want, rtol=2e-2), "điểm fp32 lệch quá nhiều"
    use = got["col_nll"][:, :3] if text else got["col_nll"]
    assert np.allclose(use.sum(1), got["nll"].mean(1), rtol=1e-4), "cộng các cột không ra điểm cả hàng"
    assert (got["ot"] > 0).all() and (got["ent"] > 0).all() and np.isfinite(got["otv"]).all()
    assert np.allclose(got["col_ot"][:, 1:3], got["col_otv"][:, 1:3]) and not np.allclose(got["col_ot"][:, 0], got["col_otv"][:, 0]), "OT-số phải chỉ khác ở cột số"
# Điểm OT biết khoảng cách số: đoán gần đúng phải rẻ hơn đoán xa, và bằng đúng chênh lệch giá trị
N_ = C.Numbers(tok, C.device())
ids = tuple(tok("-0.5")["input_ids"])
assert N_.parse(ids) == [(2, 1.0, 0.5), (1, 1.0, 0.5), (3, 1.0, 0.5), (1, 0.1, 0.5)], N_.parse(ids)
assert N_.parse(tuple(tok("12.0")["input_ids"]))[0] == (4, 10.0, 12.0) and N_.parse(tuple(tok("abc")["input_ids"])) is None


def one(true, guess, kind, place, x=0.5):
    pr = torch.zeros(1, len(tok), device=C.device())
    pr[0, tok.convert_tokens_to_ids(guess)] = 1
    t = torch.tensor([tok.convert_tokens_to_ids(true)], device=C.device())
    return float(N_.cost(pr, t, pr.gather(1, t[:, None])[:, 0], torch.tensor([[kind, place, x]], device=C.device()), torch.ones(1, device=C.device())))


assert abs(one("1", "2", 1, 0.1) - 0.1) < 1e-5 and abs(one("1", "9", 1, 0.1) - 0.8) < 1e-5 and abs(one("5", "5", 1, 1)) < 1e-5
assert abs(one("-", "3", 2, 1, 1.2) - 2.4) < 1e-5 and abs(one("3", "-", 4, 1, 1.2) - 2.4) < 1e-5 and one("7", "9", 0, 1) == 1
C.write_trace(m, df, np.array([0, 1, 0]), [0, 2], E, tmp / "t.jsonl.gz")
print("TẤT CẢ KIỂM TRA ĐẠT")
