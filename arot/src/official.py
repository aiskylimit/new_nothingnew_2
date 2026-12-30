"""Chạy script CHÍNH THỨC của DiSPaT mà không sửa file của họ, và ghi thêm số đo để phân tích.

    RUN_SEED=42 DIAG=<file log> python official.py {sft|gen|dispat|otsp} <tham số của script gốc>

otsp (OT self-play) dùng lại nguyên script dispat, chỉ đổi loss của phần hàng giả, xem otsp_loss.
Với sft, gen, dispat: không đổi loss, optimizer hay siêu tham số. Chỉ khác ở các điểm sau:
  * đặt seed (script gốc khai báo --seed nhưng không dùng cho sinh mẫu và self-play);
  * dispat: cắt phần đệm thừa (gốc đệm mọi hàng lên 2048 token; attention mask đã che phần này); batch dài thì tính từng nhóm hàng để đỡ bộ nhớ;
  * dispat: bỏ lần chấm điểm bên trong, vì score.py chấm mọi phương pháp với cùng thứ tự cột;
  * sft, dispat: lưu định kỳ để chạy tiếp khi job hết giờ. dispat, otsp ra đúng kết quả như chạy một mạch; sft (HF Trainer) giữ đúng hàng, chỉ thứ tự xáo cột sau đó khác;
  * gen: bỏ các biến môi trường ép vLLM 0.5.4 dùng engine cũ, vì B200 cần vLLM mới;
  * gen: nếu GEN_BACKEND=hf thì lấy mẫu bằng HuggingFace thay cho vLLM (cùng prompt, temperature, top_p, dấu dừng).
"""
import functools
import math
import os
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

import common as C

SCRIPT = {"sft": "SFT/train_anollm.py",
          "gen": "DiSPaT/generate_dispat_samples_vllm.py", "dispat": "DiSPaT/train_dispat.py",
          "otsp": "DiSPaT/train_dispat.py"}
EXPECT = {"vifd": (15420, 923), "fakejob": (17880, 866), "seismic": (2584, 170), "ecoli": (336, 9), "lymphography": (148, 6),
          "20news-0": (3090, 154), "20news-1": (2514, 125), "20news-2": (2497, 124), "20news-3": (615, 30),
          "20news-4": (1657, 82), "20news-5": (1532, 76)}


def load_script(rel, drop=()):
    path = C.DISPAT / rel
    sys.path.insert(0, str(path.parent))
    src = "\n".join("" if any(line.startswith(d) for d in drop) else line for line in path.read_text(encoding="utf-8").splitlines())
    mod = types.ModuleType("dispat_" + path.stem)
    mod.__file__ = str(path)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))  # số token (kể cả đệm) đi qua model cùng lúc; chỉ để giới hạn bộ nhớ GPU


def trimmed(orig):
    """Cùng giá trị và gradient như hàm gốc, nhưng cắt đệm thừa, và batch dài thì tính từng nhóm hàng rồi ghép lại (giá trị của mỗi hàng độc lập với hàng khác)."""
    from torch.utils.checkpoint import checkpoint

    def get_batch_logps(model, input_ids, attention_mask, requires_grad=False):
        if attention_mask[:, 0].all():  # đệm bên phải
            n = int(attention_mask.sum(1).max())
            input_ids, attention_mask = input_ids[:, :n], attention_mask[:, :n]
        k = max(1, MAX_TOKENS // input_ids.shape[1])
        if len(input_ids) <= k:
            return orig(model, input_ids, attention_mask, requires_grad)
        out = []
        for i, a in zip(input_ids.split(k), attention_mask.split(k)):
            out.append(checkpoint(orig, model, i, a, True, use_reentrant=False) if requires_grad else orig(model, i, a, False))
        return torch.cat(out)
    return get_batch_logps


def otsp_loss(m, weights, M):
    """OT self-play: như loss DiSPaT nhưng thay `min(log tỉ lệ giả, log(1 - eps))` bằng `max(log tỉ lệ giả, -M w)`.

    w (trung bình 1) là mức sai của hàng giả do OT đo. Hàng giả bị đẩy xuống tới khi log tỉ lệ <= -M w rồi dừng: sai nhiều thì đẩy xa, giống thật (w = 0) thì thôi.
    Chặn dưới giữ cho model không bị phá, còn kẹp trên của DiSPaT làm hàng giả không có gradient ở đầu vòng.
    """
    def loss_fn(policy, ref, ch, rj, beta, eps, device, f_divergence_type="identity"):
        lps = [m.get_batch_logps(net, b["input_ids"].to(device), b["attention_mask"].to(device), requires_grad=net is policy) for b in (ch, rj) for net in (policy, ref)]
        c_rho, l = beta * (lps[0] - lps[1]), lps[2] - lps[3]
        r_rho = beta * floor(l, M * weights(len(l)).to(l))
        return -torch.nn.functional.logsigmoid(c_rho - m.f_star_conjugate(r_rho, f_type=f_divergence_type)).mean(), c_rho.detach().mean(), r_rho.detach().mean()
    return loss_fn


def floor(l, d):
    return torch.where(l > -d, l, -d)


def instrument_dispat(m, log, args, quick, emb, tokenizer, text_cols, max_len, snap=None, ot=None):
    """Bọc spin_loss: giá trị trả về y nguyên, chỉ đọc thêm các số trung gian. ot = (hàm lấy trọng số của batch, M) khi chạy OT self-play."""
    caps, st = [], {"n": 0, "t": snap.t0 if snap else time.time()}
    base = trimmed(m.get_batch_logps)
    orig_loss = otsp_loss(m, *ot) if ot else m.spin_loss

    def get_batch_logps(*a, **k):
        r = base(*a, **k)
        caps.append(r)
        return r

    def spin_loss(policy, ref, ch, rj, beta, eps, device, f_divergence_type="identity"):
        n, S = st["n"], args["steps"]
        st["n"] += 1
        if snap and snap.phantom:  # bước đã làm trước khi bị ngắt: script gốc gặp loss không hữu hạn thì bỏ qua bước, không cập nhật gì
            return torch.tensor(float("nan")), None, None
        if n % max(1, S // 4) == 0:
            net = types.SimpleNamespace(model=policy, tokenizer=tokenizer, textual_columns=text_cols, max_length_dict=max_len)
            log(kind="quick", step=n, **quick(net, emb, args["bs"] * 2))
        caps.clear()
        res = orig_loss(policy, ref, ch, rj, beta, eps, device, f_divergence_type)
        if n % max(1, S // 200) == 0:
            pc, rc, pr, rr = caps  # thứ tự gọi trong code gốc: thật/mới, thật/đối thủ, giả/mới, giả/đối thủ
            c_lr, r_lr = (pc - rc), (pr - rr)
            if ot:
                goal = ot[1] * ot[0](len(pr), False).to(pr)
                active, r_eff = r_lr > -goal, floor(r_lr, goal)
            else:
                active, r_eff = r_lr < math.log(1 - eps), torch.clamp(r_lr, max=math.log(1 - eps))
            c_rho, r_rho = beta * c_lr, beta * r_eff
            fr = m.f_star_conjugate(r_rho, f_type=f_divergence_type)
            w = torch.sigmoid(-(c_rho - fr)).detach()
            same = [(ch["input_ids"][i] == rj["input_ids"][i]).all().item() for i in range(len(pc))]
            rec = dict(loss=res[0].item(), nll_real=-pc.mean().item(), nll_fake=-pr.mean().item(),
                       nll_real_opp=-rc.mean().item(), nll_fake_opp=-rr.mean().item(),
                       lr_real=c_lr.mean().item(), lr_fake=r_lr.mean().item(), lr_fake_min=r_lr.min().item(),
                       fake_active=active.float().mean().item(), fake_identical=float(np.mean(same)), weight=w.mean().item())
            if n % max(1, S // 20) == 0:
                g = [p for p in policy.parameters() if p.requires_grad]
                a, b, cos = C.grad_pair(-(w * c_rho).mean(), (w * fr).mean(), g)
                rec.update(g_real=a, g_fake=b, g_cos=cos)
            log(kind="train", step=n, sec=time.time() - st["t"], **rec)
        return res

    m.get_batch_logps, m.spin_loss = get_batch_logps, spin_loss


class HFLLM:
    """Thay cho vllm.LLM khi vLLM không chạy được trên máy. Lấy mẫu cùng phân phối, chỉ chậm hơn."""

    def __init__(self, model, max_model_len=2048, **_):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left")
        self.tok.pad_token = self.tok.eos_token
        self.net = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).to(C.device()).eval()
        self.max_len, self.words = max_model_len, [self.tok.decode([i]) for i in range(len(self.tok))]

    @torch.no_grad()
    def generate(self, prompts, sp):
        from transformers import StoppingCriteriaList
        chars = [s for s in sp.stop if s != self.tok.eos_token]
        assert all(len(s) == 1 for s in chars)
        dev = self.net.device
        halt = torch.tensor([any(s in w for s in chars) for w in self.words] + [False] * max(0, self.net.config.vocab_size - len(self.words)), device=dev)
        halt[self.tok.eos_token_id] = True
        ids = [self.tok(q)["input_ids"][-(self.max_len - sp.max_tokens):] for q in prompts]
        order, res, i = sorted(range(len(ids)), key=lambda j: -len(ids[j])), [None] * len(ids), 0
        while i < len(order):
            n = max(1, min(256, 200_000 // (len(ids[order[i]]) + sp.max_tokens)))
            part = order[i:i + n]
            enc = self.tok.pad({"input_ids": [ids[j] for j in part]}, return_tensors="pt").to(dev)
            out = self.net.generate(**enc, do_sample=True, temperature=sp.temperature, top_p=sp.top_p, top_k=0, max_new_tokens=sp.max_tokens,
                                    pad_token_id=self.tok.eos_token_id, stopping_criteria=StoppingCriteriaList([lambda x, *_a, **_k: halt[x[:, -1]]]))
            for j, text in zip(part, self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                for s in chars:
                    text = text.split(s)[0]
                res[j] = types.SimpleNamespace(outputs=[types.SimpleNamespace(text=text)])
            i += n
        return res


def arg(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def resumable(m, total, weights=None):
    """Lưu định kỳ trong script self-play gốc mà không sửa nó: bọc DataLoader và AdamW mà script gọi."""
    snap, D = C.Snap(total), torch.utils.data
    orig_dl, orig_opt = D.DataLoader, torch.optim.AdamW
    none = dict.fromkeys(("chosen_input_ids", "chosen_attention_mask", "rejected_input_ids", "rejected_attention_mask"))

    class DL(C.Loader):
        def __iter__(self):
            for b in super().__iter__():
                yield none if b is None else b

    def data_loader(*a, **k):
        dl = orig_dl(*a, **k)
        return DL(dl, snap) if k.get("shuffle") else dl

    def adamw(*a, **k):
        snap.opt = orig_opt(*a, **k)
        return snap.opt
    D.DataLoader, torch.optim.AdamW = data_loader, adamw
    m.print = lambda *a, **k: None if snap.phantom else print(*a, **k)
    pend, held = [], []
    if weights is not None:
        cls = m.SPINDatasetForAnomalyDetection
        get, init = cls.__getitem__, cls.__init__

        def __init__(self, pairs, *a, **k):
            assert len(pairs) == len(weights), "số trọng số OT khác số cặp"
            init(self, pairs, *a, **k)

        def __getitem__(self, i):
            pend.append(float(weights[i]))
            return get(self, i)
        cls.__init__, cls.__getitem__ = __init__, __getitem__

    def batch_weights(n, new=True):
        if new:
            held[:] = pend
            pend.clear()
        assert len(held) == n
        return torch.tensor(held)
    return snap, batch_weights


def resumable_sft(A, seed, steps, diag):
    """SFT dùng HuggingFace Trainer: để Trainer tự lưu theo thời gian và tự chạy tiếp."""
    import json
    import shutil
    from transformers import TrainerCallback
    TA, orig_train = A.TrainingArguments, A.AnoLLMTrainer.train
    box = Path(os.environ["SNAP"] + "_hf") if os.environ.get("SNAP") else None
    sig = os.environ.get("SNAP_SIG", "")
    if box and box.exists() and (not (box / "SIG").exists() or (box / "SIG").read_text() != sig):
        shutil.rmtree(box)
    if box:
        box.mkdir(parents=True, exist_ok=True)
        (box / "SIG").write_text(sig)

    class Timer(TrainerCallback):
        last = time.time()

        def on_step_end(self, args, state, control, **k):
            if box and time.time() - self.last > C.SNAP_SEC and state.global_step < state.max_steps:
                control.should_save, self.last = True, time.time()
            return control

    def complete(d):
        try:
            return json.loads((d / "trainer_state.json").read_text())["global_step"]  # Trainer ghi file này sau cùng
        except (OSError, ValueError, KeyError):
            return None

    def train(self, *a, **k):
        self.add_callback(Timer())
        ck = [(n, d) for d in (box.glob("checkpoint-*") if box else ()) for n in [complete(d)] if n]
        if ck:
            print(f"CHẠY TIẾP từ bước {max(ck)[0]}/{steps}", flush=True)
            k["resume_from_checkpoint"] = str(max(ck)[1])
        r = orig_train(self, *a, **k)
        log = C.Log(diag)
        for h in self.state.log_history:
            log(kind="train", **{q: v for q, v in h.items() if isinstance(v, (int, float))})
        return r
    # HF Trainer luôn tự đặt seed 42, nên phải truyền seed vào đây
    A.TrainingArguments = lambda out, **k: TA(str(box or out), **{**k, "seed": seed, "logging_steps": max(1, steps // 200), "save_total_limit": 1, "report_to": "none"})
    A.AnoLLMTrainer.train = train


def main():
    kind = sys.argv.pop(1)
    seed, diag = int(os.environ.get("RUN_SEED", "42")), os.environ.get("DIAG")
    if kind == "sft":
        import SFT.anollm as A
        resumable_sft(A, seed, int(arg("--max_steps")), diag)
        m = load_script(SCRIPT[kind])
    elif kind == "gen":
        if os.environ.get("GEN_BACKEND") == "hf":
            v = types.ModuleType("vllm")
            v.LLM, v.SamplingParams = HFLLM, lambda **k: types.SimpleNamespace(**k)
            sys.modules["vllm"] = v
        m = load_script(SCRIPT[kind], drop=('os.environ["VLLM_',))
        m.LLM = functools.partial(m.LLM, seed=seed)
    elif kind in ("dispat", "otsp"):
        from evaluate.data_utils import get_max_length_dict, get_text_columns
        from transformers import AutoTokenizer
        m = load_script(SCRIPT[kind])
        ds, model = arg("--dataset"), arg("--model")
        tok = AutoTokenizer.from_pretrained(C.BASE_MODEL[model])
        tok.pad_token = tok.eos_token
        steps = int(arg("--max_steps"))
        snap, weights = resumable(m, steps, np.load(os.environ["OTSP_W"]) if kind == "otsp" else None)
        instrument_dispat(m, C.Log(diag, snap), dict(steps=steps, bs=int(arg("--batch_size"))),
                          C.Quick(ds, arg("--data_dir")), C.load_cost_embedding(model, C.device()),
                          tok, get_text_columns(ds), get_max_length_dict(ds), snap, (weights, float(os.environ.get("OTSP_M", "0.1"))) if kind == "otsp" else None)
        m.evaluate_model_metrics = lambda *a, **k: (None,) * 6
    if C.LIMIT:
        full = m.load_data
        m.load_data = lambda a: C.shrink(full(a))
    C.set_seed(seed)
    m.main()


if __name__ == "__main__":
    main()
