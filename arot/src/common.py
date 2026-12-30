"""Phần dùng chung: đường dẫn, seed, dữ liệu, chấm điểm, vết token và số đo gradient.

Code gốc của DiSPaT nằm nguyên trong third_party/DiSPaT, ta chỉ import.
"""
import argparse
import ctypes
import gzip
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DISPAT = ROOT / "third_party" / "DiSPaT"
sys.path.insert(0, str(DISPAT))
if os.environ.get("AROT_CHILD"):  # bộ điều phối bị tắt đột ngột thì tiến trình này cũng tắt, không chiếm GPU của người khác
    ctypes.CDLL(None).prctl(1, 9)

# tên giống HuggingFace nhưng là thư mục: run.py đặt sẵn liên kết HuggingFaceTB/SmolLM-360M trong thư mục đang chạy
BASE_MODEL = {"smol": "HuggingFaceTB/SmolLM-135M", "smol-360": "HuggingFaceTB/SmolLM-360M"}
PERM_SEED = 2026  # mọi model được chấm bằng đúng cùng các thứ tự cột
SNAP_SEC = float(os.environ.get("SNAP_SEC", "600"))
LIMIT = int(os.environ.get("SMOKE_LIMIT", "0"))  # > 0 chỉ khi chạy thử


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shrink(data):
    """Chỉ dùng khi chạy thử: cắt nhỏ train và test nhưng vẫn giữ đủ hai lớp trong test."""
    Xtr, Xte, ytr, yte = data
    if not LIMIT:
        return data
    keep = np.sort(np.r_[np.where(yte == 0)[0][:LIMIT], np.where(yte == 1)[0][:LIMIT // 4]])
    return Xtr.iloc[:4 * LIMIT], Xte.iloc[keep], ytr[:4 * LIMIT], yte[keep]


def load_split(dataset, data_dir):
    """Đúng cách chia của script gốc: n_splits=1, split 0, seed chia 42, chuẩn hoá 'standard'."""
    from evaluate.data_utils import load_data
    a = argparse.Namespace(dataset=dataset, data_dir=str(data_dir), n_splits=1, split_idx=0, train_ratio=0.5,
                           seed=42, setting="semi_supervised", binning="standard", n_buckets=10)
    Xtr, Xte, ytr, yte = shrink(load_data(a))
    return Xtr, Xte, np.asarray(ytr).astype(int), np.asarray(yte).astype(int)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_anollm(path, dataset):
    from SFT.anollm import AnoLLM
    from evaluate.data_utils import get_max_length_dict, get_text_columns
    m = AnoLLM(str(path), max_length_dict=get_max_length_dict(dataset), textual_columns=get_text_columns(dataset))
    m.model.to(device())
    return m


def make_dataset(m, df, is_eval=True):
    """Định dạng token giống hệt SFT và lúc chấm điểm của code gốc."""
    from SFT.anollm_dataset import AnoLLMDataset
    ds = AnoLLMDataset.from_pandas(df, preserve_index=False)
    ds.set_tokenizer(m.tokenizer)
    ds.set_textual_columns(m.textual_columns)
    ds.prepare(is_eval=is_eval, max_length_dict=m.max_length_dict)
    return ds


def load_cost_embedding(model_name, dev):
    """Embedding token đóng băng của SmolLM GỐC, đã chuẩn hoá độ dài, dùng cho chi phí (5) trong PDF."""
    from transformers import AutoModelForCausalLM
    net = AutoModelForCausalLM.from_pretrained(BASE_MODEL.get(model_name, model_name), torch_dtype=torch.float32)
    return F.normalize(net.get_input_embeddings().weight.detach().float(), dim=-1).to(dev)


def column_map(data, shape, n_col):
    """Mỗi vị trí dự đoán thuộc cột nào; n_col nghĩa là phần khung câu (tên cột, 'is', dấu phẩy, hết câu)."""
    cm = np.full(shape, n_col, np.int64)
    s, e, c = (np.asarray(data[k]) for k in ("feature_value_start", "feature_value_end", "col_indices"))
    for i in range(shape[0]):
        for j in range(n_col):
            cm[i, s[i, j]:e[i, j]] = c[i, j]
    return torch.from_numpy(cm)


KINDS = ("nll", "ot", "ent", "otv")


def token_stats(logits, y, emb, chunk=8192, num=None):
    """[4, N] theo KINDS (fp32): NLL, chi phí OT sum_v pi(v) C(y,v) với C là công thức (5), entropy, và OT biết khoảng cách số (otv).

    otv: ở ô số, C giữa hai chữ số là chênh lệch giá trị thật |a - b| x giá trị hàng (0,51 rất gần 0,52); ở chỗ khác otv = ot.
    num = (Numbers, bảng [N, 3] của Numbers.table).
    """
    out = []
    for a in range(0, len(y), chunk):
        lp, yy = F.log_softmax(logits[a:a + chunk].float(), -1), y[a:a + chunk]
        ly, pr = lp.gather(1, yy[:, None])[:, 0], lp.exp()
        ot = 0.5 * (1 - ly.exp()) + 0.25 * (1 - (emb[yy] * (pr @ emb)).sum(-1))
        out.append(torch.stack([-ly, ot, -(pr * lp).sum(-1), ot if num is None else num[0].cost(pr, yy, ly.exp(), num[1][a:a + chunk], ot)]))
    return torch.cat(out, 1)


class Numbers:
    """Chi phí theo giá trị thật cho các token của ô số. SmolLM tách mỗi chữ số thành một token."""

    def __init__(self, tok, dev):
        ids = [tok.convert_tokens_to_ids(str(d)) for d in range(10)]
        assert len(set(ids)) == 10 and tok.unk_token_id not in ids[1:]
        self.word, self.cache = {i: d for d, i in enumerate(ids)}, {}
        self.minus = [i for i in (tok.convert_tokens_to_ids(t) for t in ("-", "\u0120-")) if i is not None and i != tok.unk_token_id]
        self.dot = tok.convert_tokens_to_ids(".")
        self.digit, self.val = torch.tensor(ids, device=dev), torch.arange(10.0, device=dev)
        self.neg = torch.tensor(self.minus, device=dev)

    def parse(self, toks):
        """Mỗi token của ô: (loại, giá trị hàng, |x|). Loại: 1 chữ số, 2 dấu trừ đầu ô, 3 phần còn lại; chữ số đứng đầu ô là 4. None nếu ô không phải số."""
        if toks not in self.cache:
            s = "".join("-" if t in self.minus else "." if t == self.dot else str(self.word.get(t, "?")) for t in toks)
            try:
                x = abs(float(s))
                whole = len(s.lstrip("-").split(".")[0])
                r, k = [], 0
                for n, c in enumerate(s):
                    if c.isdigit():
                        k += 1
                        r.append((4 if n == 0 else 1, 10.0 ** (whole - k), x))
                    else:
                        r.append((2 if c == "-" and n == 0 else 3, 1.0, x))
                self.cache[toks] = r
            except ValueError:
                self.cache[toks] = None
        return self.cache[toks]

    def table(self, data, labels, shape, numeric):
        t = np.zeros((*shape, 3), np.float32)
        s, e, c = (np.asarray(data[k]) for k in ("feature_value_start", "feature_value_end", "col_indices"))
        for i, j in zip(*np.nonzero(numeric[c])):
            a, b = int(s[i, j]), int(e[i, j]) - 1  # token cuối là dấu phẩy hoặc hết câu
            r = self.parse(tuple(labels[i, a:b].tolist()))
            if r:
                t[i, a:b] = r
        return torch.from_numpy(t)

    def cost(self, pr, y, p_true, num, ot):
        kind, place, x = num.unbind(1)
        pd, pm = pr[:, self.digit], pr[:, self.neg].sum(1)
        first = kind == 4
        yd = (self.digit[None] == y[:, None]).float() @ self.val
        near = (pd * (yd[:, None] - self.val[None]).abs()).sum(1) * place
        digit = near + torch.where(first, pm * 2 * x, 0) + (1 - pd.sum(1) - torch.where(first, pm, 0)).clamp(min=0)
        minus = pd.sum(1) * 2 * x + (1 - pd.sum(1) - pm).clamp(min=0)
        return torch.where(kind == 0, ot, torch.where((kind == 1) | first, digit, torch.where(kind == 2, minus, 1 - p_true)))


@torch.no_grad()
def score(m, df, emb, n_perm, batch_size, part=None):
    """Chấm điểm mọi hàng. Điểm càng cao càng bất thường.

    nll_official [n, perm]: đúng phép tính của code gốc (cross-entropy trên logit bf16) -> dùng cho Table 1
    nll, ot, ent, otv [n, perm]: tính ở fp32
    col_nll, col_ot, col_ent [n, số cột + 1]: phần đóng góp của từng cột, trung bình qua hoán vị; cột cuối là khung câu
    """
    from SFT.anollm_dataset import AnoLLMDataCollator
    model, dev = m.model, next(m.model.parameters()).device
    was_training = model.training
    model.eval()
    ds, C = make_dataset(m, df), len(df.columns)
    names = ds.get_column_names()
    text = [i for i, c in enumerate(names) if c in m.textual_columns]
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=AnoLLMDataCollator(m.tokenizer))
    numeric = np.array([str(t).startswith(("float", "int", "uint")) for t in df.dtypes])
    num = Numbers(m.tokenizer, dev) if numeric.any() else None
    out = {k: np.zeros((len(df), n_perm)) for k in ("nll_official",) + KINDS}
    col = {k: np.zeros((len(df), C + 1)) for k in KINDS}
    state = random.getstate()
    random.seed(PERM_SEED)
    p0, last, sig = 0, time.time(), os.environ.get("SNAP_SIG", "")
    if part and Path(part).exists():  # lần trước bị ngắt: chấm tiếp từ hoán vị kế tiếp
        z = np.load(part)
        if str(z["sig"]) == sig:
            p0 = int(z["p"])
            for k in out:
                out[k][:] = z["out_" + k]
            for k in col:
                col[k][:] = z["col_" + k]
    with torch.random.fork_rng(devices=[]):  # DataLoader lấy số ngẫu nhiên; không để ảnh hưởng tới việc train
        for p in range(n_perm):
            ds.shuffle_column_order()
            if p < p0:
                continue
            if part and p > p0 and time.time() - last > SNAP_SEC:
                tmp = Path(part).with_name("w_" + Path(part).name)
                np.savez(tmp, sig=sig, p=p, **{"out_" + k: v for k, v in out.items()}, **{"col_" + k: v for k, v in col.items()})
                os.replace(tmp, part)
                last = time.time()
            i0 = 0
            for data in dl:
                ids, att = data["input_ids"].to(dev), data["attention_mask"].to(dev)
                with torch.autocast(dev.type, torch.bfloat16, enabled=model.dtype == torch.float32):
                    logits = model(ids, attention_mask=att).logits[:, :-1]
                y, mask = ids[:, 1:], att[:, 1:].bool()
                cm = column_map(data, tuple(mask.shape), C).to(dev)
                cnt = torch.zeros(len(ids), C + 1, device=dev).scatter_add_(1, cm, mask.float())

                def by_col(v):
                    s = torch.zeros(len(ids), C + 1, device=dev).scatter_add_(1, cm, v * mask)
                    if text:  # code gốc lấy trung bình trên các cột chữ dài và bỏ phần khung câu
                        s[:, text] /= cnt[:, text].clamp(min=1)
                    return s

                def total(s):
                    return (s[:, :C] if text else s).sum(1).cpu().numpy()

                i1 = i0 + len(ids)
                off = F.cross_entropy(logits.transpose(1, 2), y, reduction="none").float()
                out["nll_official"][i0:i1, p] = total(by_col(off))
                tab = (num, num.table(data, data["input_ids"][:, 1:].numpy(), tuple(mask.shape), numeric).to(dev)[mask]) if num else None
                for k, v in zip(KINDS, token_stats(logits[mask], y[mask], emb, num=tab)):
                    full = torch.zeros(mask.shape, device=dev)
                    full[mask] = v
                    s = by_col(full)
                    out[k][i0:i1, p] = total(s)
                    col[k][i0:i1] += s.cpu().numpy() / n_perm
                i0 = i1
    random.setstate(state)
    model.train(was_training)
    out.update({"col_" + k: v for k, v in col.items()})
    return out


def save_scores(m, dataset, data_dir, emb, path, n_perm, batch_size, detail=True):
    """Lưu điểm test (và 500 hàng train để xem học thuộc). detail=False cho các vòng giữa, file nhỏ hơn."""
    path = Path(path)
    if path.exists():
        return
    Xtr, Xte, _, yte = load_split(dataset, data_dir)
    part = path.with_name("tmp_part_" + path.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    te, tr = score(m, Xte, emb, n_perm, batch_size, part), score(m, Xtr.iloc[:500], emb, min(3, n_perm), batch_size)
    d = {"y": yte.astype(np.int8), "columns": np.array([str(c) for c in Xte.columns] + ["<khung câu>"]), "n_perm": n_perm,
         "nll_official": (te["nll_official"] if detail else te["nll_official"].mean(1, keepdims=True)).astype(np.float32)}
    for k in KINDS:
        d[k] = te[k].mean(1).astype(np.float32)
        d["train_" + k] = tr[k].mean(1).astype(np.float32)
        d["train_col_" + k] = tr["col_" + k].mean(0).astype(np.float32)
        if detail:
            d["col_" + k] = te["col_" + k].astype(np.float16)
    tmp = path.with_name("tmp_" + path.name)
    np.savez_compressed(tmp, **d)
    os.replace(tmp, path)
    part.unlink(missing_ok=True)
    from sklearn.metrics import roc_auc_score
    print(path.name, {k: round(100 * roc_auc_score(yte, te[k].mean(1)), 1) for k in ("nll_official",) + KINDS}, flush=True)


class Quick:
    """Đo nhanh trong lúc train: NLL trên hàng train, hàng thường chưa thấy, hàng bất thường. Chỉ để quan sát, không để chọn model."""

    def __init__(self, dataset, data_dir, n=256):
        import pandas as pd
        Xtr, Xte, _, yte = load_split(dataset, data_dir)
        rng = np.random.default_rng(0)
        pick = [rng.permutation(np.where(yte == c)[0])[:n] for c in (0, 1)]
        parts = [Xtr.iloc[:n], Xte.iloc[pick[0]], Xte.iloc[pick[1]]]
        self.df, self.g = pd.concat(parts, ignore_index=True), np.repeat([0, 1, 2], [len(p) for p in parts])

    def __call__(self, m, emb, batch_size):
        from sklearn.metrics import roc_auc_score
        s = score(m, self.df, emb, 1, batch_size)
        r = {f"q_{k}_{w}": float(s[k][self.g == i].mean()) for k in KINDS for i, w in enumerate(("train", "normal", "anomaly"))}
        t = self.g > 0
        for k in KINDS:
            r[f"q_auc_{k}"] = 100 * float(roc_auc_score(self.g[t] == 2, s[k][t, 0]))
        return r


def grad_pair(la, lb, params):
    """Độ lớn hai gradient và góc giữa chúng."""
    ga = torch.autograd.grad(la, params, retain_graph=True, allow_unused=True)
    gb = torch.autograd.grad(lb, params, retain_graph=True, allow_unused=True)
    aa = bb = ab = 0.0
    for x, z in zip(ga, gb):
        if x is not None:
            aa += x.float().pow(2).sum().item()
        if z is not None:
            bb += z.float().pow(2).sum().item()
        if x is not None and z is not None:
            ab += (x.float() * z.float()).sum().item()
    return aa ** 0.5, bb ** 0.5, ab / max((aa * bb) ** 0.5, 1e-30)


@torch.no_grad()
def write_trace(m, df, y, rows, emb, path, max_tok=300):
    """Vết từng token của vài hàng test cố định (giống nhau cho mọi model): token, cột, nll, ot, entropy, 3 dự đoán đầu."""
    model, dev, tok = m.model, next(m.model.parameters()).device, m.tokenizer
    model.eval()
    ds, C = make_dataset(m, df.iloc[rows]), len(df.columns)
    names = ds.get_column_names() + ["<khung câu>"]
    state = random.getstate()
    random.seed(PERM_SEED)
    ds.shuffle_column_order()
    random.setstate(state)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            it = ds._getitem(i)
            ids = torch.tensor([it["input_ids"]], device=dev)
            cm = column_map({k: [it[k]] for k in ("feature_value_start", "feature_value_end", "col_indices")}, (1, ids.shape[1] - 1), C)[0]
            with torch.autocast(dev.type, torch.bfloat16, enabled=model.dtype == torch.float32):
                logits = model(ids).logits[0, :-1][:max_tok].float()
            yy = ids[0, 1:][:max_tok]
            st = token_stats(logits, yy, emb)[:3].T.tolist()
            p, v = logits.softmax(-1).topk(3)
            f.write(json.dumps({"row": int(r), "y": int(y[r]), "tokens": [
                [tok.decode([int(yy[t])]), names[int(cm[t])], *[round(z, 3) for z in st[t]],
                 [[tok.decode([int(b)]), round(float(a), 3)] for a, b in zip(p[t], v[t])]] for t in range(len(yy))]}, ensure_ascii=False) + "\n")


class Log:
    """Ghi JSON từng dòng. Nếu đang chạy tiếp thì bỏ các dòng ghi sau bản lưu rồi ghi nối vào."""

    def __init__(self, path, snap=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path, more = path, bool(snap and snap.st and Path(path).exists())
        if more:
            os.truncate(path, min(snap.st["log_pos"], os.path.getsize(path)))
        self.f = open(path, "a" if more else "w", encoding="utf-8")
        if snap:
            snap.log = self

    def __call__(self, **rec):
        self.f.write(json.dumps({k: (float(f"{v:.6g}") if isinstance(v, float) else v) for k, v in rec.items()}, ensure_ascii=False) + "\n")
        self.f.flush()


def get_rng():
    return random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None


def set_rng(r):
    random.setstate(r[0])
    np.random.set_state(r[1])
    torch.set_rng_state(r[2])
    if r[3] is not None:
        torch.cuda.set_rng_state_all(r[3])


class Snap:
    """Bản lưu giữa lúc train, để job bị dừng vì hết giờ thì chạy tiếp được mà kết quả không đổi.

    Lưu tham số, optimizer, mọi bộ sinh số ngẫu nhiên và vị trí trong lượt dữ liệu. File ở $SNAP; $SNAP_SIG để không dùng nhầm bản của cấu hình khác.
    """

    def __init__(self, total, tag=""):
        self.path = Path(os.environ["SNAP"]) if os.environ.get("SNAP") else None
        self.total, self.sig = total, os.environ.get("SNAP_SIG", "") + tag
        self.opt = self.log = self.st = None
        self.n, self.phantom, self.extra, self.last = 0, False, {}, time.time()
        if self.path and self.path.exists():
            try:
                st = torch.load(self.path, map_location="cpu", weights_only=False)  # file do chính gói này ghi
                self.st = st if st["sig"] == self.sig else None
            except Exception as e:  # noqa: BLE001
                print("Bỏ bản lưu hỏng:", e, flush=True)
        if self.st:
            print(f"CHẠY TIẾP từ bước {self.st['n']}/{total}", flush=True)
        self.t0 = time.time() - (self.st["sec"] if self.st else 0)

    def params(self):
        return [p for g in self.opt.param_groups for p in g["params"]]

    def maybe_save(self, epoch, epoch_rng, i):
        if not self.path or self.n >= self.total or time.time() - self.last < SNAP_SEC:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        torch.save(dict(sig=self.sig, n=self.n, epoch=epoch, epoch_rng=epoch_rng, i=i, rng=get_rng(), params=[p.detach().cpu() for p in self.params()],
                        opt=self.opt.state_dict(), log_pos=os.path.getsize(self.log.path) if self.log else 0, extra=dict(self.extra), sec=time.time() - self.t0), tmp)
        os.replace(tmp, self.path)
        self.last = time.time()

    @torch.no_grad()
    def restore(self):
        for p, q in zip(self.params(), self.st["params"], strict=True):
            p.copy_(q)
        self.opt.load_state_dict(self.st["opt"])
        self.extra.update(self.st["extra"])
        set_rng(self.st["rng"])
        self.st, self.last = None, time.time()


class Loader:
    """Bọc DataLoader một tiến trình. Khi chạy tiếp, các bước đã làm được trả về là `None` (không tính gì), rồi khôi phục đúng trạng thái."""

    def __init__(self, dl, snap):
        self.dl, self.snap, self.epoch = dl, snap, -1

    def __len__(self):
        return len(self.dl)

    def _skip(self, k):
        self.snap.phantom = True
        for _ in range(k):
            self.snap.n += 1
            yield None
        self.snap.phantom = False

    def __iter__(self):
        sn, i = self.snap, 0
        self.epoch += 1
        if sn.st and self.epoch < sn.st["epoch"]:
            yield from self._skip(len(self.dl))
            return
        if sn.st:
            set_rng(sn.st["epoch_rng"])
        rng = get_rng()
        it = iter(self.dl)
        if sn.st:
            i = sn.st["i"]
            for _ in range(i):
                next(it._sampler_iter)  # bỏ qua chỉ số hàng, không đọc hàng
            yield from self._skip(i)
            sn.restore()
        while True:
            sn.maybe_save(self.epoch, rng, i)
            try:
                b = next(it)
            except StopIteration:
                return
            sn.n, i = sn.n + 1, i + 1
            yield b
