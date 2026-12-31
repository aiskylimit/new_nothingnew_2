"""Train tiếp từ checkpoint SFT, K vòng x S bước, chỉ dùng hàng thật.

--method sft_cont   SFT train tiếp (đối chứng cùng số bước)
--method arot       idea của thầy, bản đã sửa (losses.py)
--method arot_flat  như arot nhưng chi phí phẳng: kiểm tra hình học token có giá trị gì không (PDF mục 4)
--method arot_orig  loss (14) nguyên bản
--method arot_w     loss (14) nhưng số hạng phủ định có trọng số từng token: chỉ đẩy phần sai và chuyển sang chỗ còn thiếu (evidence.py)

Tất cả dùng chung optimizer với DiSPaT (AdamW, lr cố định, cắt gradient 0.7, tạo mới mỗi vòng) và,
với cùng seed, thấy đúng cùng các batch và cùng thứ tự cột.
"""
import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import common as C
from losses import arot_loss, cost_rows

p = argparse.ArgumentParser()
p.add_argument("--method", choices=["sft_cont", "arot", "arot_flat", "arot_orig", "arot_w"], required=True)
p.add_argument("--init", required=True, help="checkpoint SFT")
p.add_argument("--dataset", required=True)
p.add_argument("--data_dir", required=True)
p.add_argument("--out", required=True)
p.add_argument("--score_dir", required=True)
p.add_argument("--diag_dir", required=True)
p.add_argument("--model", default="smol-360")
p.add_argument("--rounds", type=int, default=4)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--batch_size", type=int, default=16)
p.add_argument("--lr", type=float, default=5e-5)
p.add_argument("--beta", type=float, default=0.5)
p.add_argument("--push", type=float, default=1.0, help="arot_w: lực của số hạng phủ định có trọng số, so với phần học hàng thật")
p.add_argument("--kappa", type=float, default=20.0, help="arot_w: độ tin vào model so với hàng xóm; lớn hơn thì thận trọng hơn, đẩy ít hơn")
p.add_argument("--k", type=int, default=20, help="arot_w: hàng gần thứ k định bán kính lấy bằng chứng")
p.add_argument("--rho", type=float, default=0.8, help="arot_w: 0 = mọi cột như nhau khi tìm hàng giống, 1 = chỉ theo mức liên quan với cột đang đoán")
p.add_argument("--fp32", type=int, default=0, help="1: trọng số fp32 + autocast bf16; 0: bf16 như code gốc")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--n_perm", type=int, default=21)
p.add_argument("--mid_perm", type=int, default=5, help="số hoán vị khi chấm các vòng giữa")
a = p.parse_args()

out, S, K = Path(a.out), a.steps, a.rounds
out.mkdir(parents=True, exist_ok=True)
conf = {k: getattr(a, k) for k in ("method", "dataset", "model", "rounds", "steps", "batch_size", "lr", "beta", "fp32", "seed")}
if a.method == "arot_w":
    conf.update(push=a.push, kappa=a.kappa, k=a.k, rho=a.rho)
if (out / "args.json").exists() and json.loads((out / "args.json").read_text()) != conf:
    raise SystemExit(f"{out} được train với cấu hình khác. Đổi tên thư mục work/ và output/ rồi chạy lại.")
(out / "args.json").write_text(json.dumps(conf, indent=1))
Xtr = C.load_split(a.dataset, a.data_dir)[0]

done = [k for k in range(K) if (out / f"round{k}" / "DONE").exists()]  # chạy tiếp từ vòng gần nhất đã lưu xong
start = max(done) + 1 if done else 0
m = C.load_anollm(out / f"round{start-1}" if start else a.init, a.dataset)
if a.fp32:
    m.model.float()
model, dev = m.model, C.device()
params = [q for q in model.parameters() if q.requires_grad]
emb = C.load_cost_embedding(a.model, dev)
ds, n_col = C.make_dataset(m, Xtr), len(Xtr.columns)
numeric = torch.tensor([str(t).startswith(("float", "int", "uint")) for t in Xtr.dtypes] + [False])
names = [str(c) for c in Xtr.columns] + ["<khung câu>"]
quick = C.Quick(a.dataset, a.data_dir)
from SFT.anollm_dataset import AnoLLMDataCollator  # noqa: E402
collate = AnoLLMDataCollator(m.tokenizer)
use_ot, weighted = a.method != "sft_cont", a.method == "arot_w"
if weighted:
    from evidence import Evidence, push_loss
    evidence, kappa = Evidence(ds, Xtr, dev, emb.shape[0], a.k, a.rho), a.kappa
    print(a.dataset, "arot_w dùng:", {q: conf[q] for q in ("k", "rho", "kappa", "push")}, flush=True)


class WithRow(torch.utils.data.Dataset):
    """Thêm chỉ số hàng vào mỗi mẫu; thứ tự lấy hàng và xáo cột không đổi."""

    def __len__(self):
        return len(ds)

    def __getitems__(self, keys):
        return [dict(x, row=int(k)) for k, x in zip(keys, ds.__getitems__(keys))]


def forward(net, ids, att):
    with torch.autocast(dev.type, torch.bfloat16, enabled=bool(a.fp32)):
        return net(ids, attention_mask=att).logits[:, :-1]


def score_round(k):
    last = k == K - 1
    C.save_scores(m, a.dataset, a.data_dir, emb, Path(a.score_dir) / f"{a.method}_r{k}.npz",
                  a.n_perm if last else min(a.mid_perm, a.n_perm), a.batch_size * 2, last)


def mean(x, sel):
    return x[sel].float().mean().item() if sel.any() else None


@torch.no_grad()
def ot_record(lp, lq, y, v, cost, cat):
    """OT làm gì ở từng loại token: 0 khung câu, 1 giá trị số, 2 giá trị chữ/phân loại."""
    n = torch.arange(len(y), device=dev)
    act, dlt = v != y, lp - lq
    rec = dict(ot_active=act.float().mean().item(), lr_true=dlt[n, y].mean().item(), lr_argmax=mean(dlt[n, v], act),
               cost_argmax=mean(cost[n, v], act), p_true=lp[n, y].exp().mean().item(), p_true_opp=lq[n, y].exp().mean().item(),
               p_argmax=mean(lp[n, v].exp(), act), p_argmax_opp=mean(lq[n, v].exp(), act), kl_opp=(lq.exp() * (lq - lp)).sum(-1).mean().item())
    for i, w in enumerate(("frame", "number", "text")):
        rec["ot_active_" + w] = mean(act, cat == i)
    return rec


def push_term(b, y_all, mask, lp, lq, small):
    """Số hạng phủ định có trọng số, đã chia cho tổng số token để cùng thang với phần học hàng thật."""
    s, e, c = (torch.as_tensor(b[k]).to(dev) for k in ("feature_value_start", "feature_value_end", "col_indices"))
    ev = evidence.counts(b["row"].to(dev), s, e, c, y_all.gather(1, e - 1))
    if ev is None:
        return lp.sum() * 0, {}, None
    r, t, cnt, n = ev
    at = (mask.flatten().cumsum(0) - 1).view(mask.shape)[r, t]
    kl, moved, got, u = push_loss(lp[at], lq[at], (cnt, n), kappa, emb)
    m = moved.sum(1)
    rec = {} if not small else dict(push_kl=kl.mean().item(), push_moved=(u * m).mean().item(), push_moved_max=m.max().item(), push_share=(u * m > 0.05).float().mean().item(),
               push_true=moved.gather(1, y_all[r, t][:, None]).mean().item(), push_n=n.median().item(), push_tokens=len(r) / len(lp))
    return kl.sum() / len(lp), rec, (r, t, at, moved, got, m, n, u, kl.detach())


if start:
    score_round(start - 1)  # phòng khi lần trước dừng giữa lúc lưu và lúc chấm
for k in range(start, K):
    C.set_seed(a.seed * 1000 + k)
    before = [q.detach().clone() for q in params]
    opp = copy.deepcopy(model).eval().requires_grad_(False) if use_ot else None
    model.train()
    opt = torch.optim.AdamW(params, lr=a.lr)
    snap = C.Snap(S, f"|{a.method}|r{k}")
    snap.opt = opt
    dl = C.Loader(torch.utils.data.DataLoader(WithRow() if weighted else ds, batch_size=a.batch_size, shuffle=True, collate_fn=collate), snap)
    log, step, t0 = C.Log(Path(a.diag_dir) / f"{a.method}_r{k}.jsonl", snap), 0, snap.t0
    snap.extra["skipped"] = 0
    while step < S:
        for b in dl:
            if b is None:  # bước đã làm ở lần chạy trước
                step += 1
                continue
            if step % max(1, S // 4) == 0:
                log(kind="quick", step=step, **quick(m, emb, a.batch_size * 2))
            big = step % max(1, S // 20) == 0
            small = big or step % max(1, S // 200) == 0
            ids, att = b["input_ids"].to(dev), b["attention_mask"].to(dev)
            mask = att[:, 1:].bool()
            y = ids[:, 1:][mask]
            lp = F.log_softmax(forward(model, ids, att)[mask].float(), -1)
            nll = -lp.gather(1, y[:, None])[:, 0]
            rec = {}
            if use_ot:
                with torch.no_grad():
                    lq = F.log_softmax(forward(opp, ids, att)[mask].float(), -1)
                    cost = cost_rows(y, emb, "flat" if a.method == "arot_flat" else "pdf")
                per_tok, v = arot_loss(lp, lq, y, cost, a.beta, a.method == "arot_orig")
                loss = per_tok.mean()
                if weighted:
                    term, prec, info = push_term(b, ids[:, 1:], mask, lp, lq, small)
                    loss = loss + a.push * term
                if small:
                    cm = C.column_map(b, tuple(mask.shape), n_col)[mask.cpu()]
                    cat = torch.where(cm == n_col, 0, torch.where(numeric[cm], 1, 2)).to(dev)
                    rec = ot_record(lp, lq, y, v, cost, cat)
                    if weighted:
                        rec.update(prec)
                if big and weighted and info:
                    r, t, at, moved, got, ms, n, u, kl = info
                    col = cm[at.cpu()]  # đẩy mạnh ở cột nào, và đẩy có lấn át phần học hàng thật không
                    log(kind="push_columns", step=step, items={names[j]: [round(x[col == j].mean().item(), 5) for x in ((u * ms).cpu(), kl.cpu(), n.cpu())] for j in sorted(set(col.tolist()))})
                    gp, gl, gc = C.grad_pair(a.push * term, per_tok.mean(), params)
                    rec.update(g_push=gp, g_learn=gl, g_push_cos=gc)
                    top, dec = ms.topk(min(8, len(ms))).indices.tolist(), m.tokenizer.decode
                    log(kind="push_examples", step=step, items=[dict(
                        column=names[int(cm[at[i]])], true=dec([int(y[at[i]])]), from_=dec([int(moved[i].argmax())]), to=dec([int(got[i].argmax())]), moved=round(ms[i].item(), 3),
                        evidence=round(n[i].item(), 1), p_from=round(lq[at[i], moved[i].argmax()].exp().item(), 3), p_to=round(lq[at[i], got[i].argmax()].exp().item(), 3)) for i in top])
                if big:
                    ga, gb, cos = C.grad_pair(loss, nll.mean(), params)
                    rec.update(g_arot=ga, g_sft=gb, g_cos=cos)
                    who = torch.where(v != y)[0]
                    if len(who):
                        pick = who[torch.linspace(0, len(who) - 1, min(8, len(who))).long().to(dev)].tolist()
                        dec = m.tokenizer.decode
                        log(kind="ot_examples", step=step, items=[dict(
                            column=names[int(cm[i])], true=dec([int(y[i])]), argmax=dec([int(v[i])]), cost=round(cost[i, v[i]].item(), 3),
                            p_true=[round(q[i, y[i]].exp().item(), 4) for q in (lq, lp)],
                            p_argmax=[round(q[i, v[i]].exp().item(), 6) for q in (lq, lp)]) for i in pick])
            else:
                loss = nll.mean()
            opt.zero_grad(set_to_none=True)
            gn = float("nan")
            if torch.isfinite(loss):
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(params, 0.7).item()
                opt.step()
            else:
                snap.extra["skipped"] += 1
            if small:
                log(kind="train", step=step, loss=loss.item(), nll=nll.mean().item(), grad=gn, sec=time.time() - t0, skipped=snap.extra["skipped"], **rec)
            step += 1
            if step >= S:
                break
    train_sec, skipped = time.time() - t0, snap.extra["skipped"]
    with torch.no_grad():
        d2 = sum((q.float() - w.float()).pow(2).sum().item() for q, w in zip(params, before))
        n2 = sum(w.float().pow(2).sum().item() for w in before)
        ch = sum((q != w).sum().item() for q, w in zip(params, before)) / sum(q.numel() for q in params)
    log(kind="quick", step=step, **quick(m, emb, a.batch_size * 2))
    log(kind="round", step=step, rel_change=(d2 / n2) ** 0.5, weights_changed=ch, skipped=skipped, train_sec=train_sec,
        peak_gb=torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0)
    print(a.dataset, a.method, f"vòng {k}: {train_sec:.0f}s, trọng số đổi {100*ch:.1f}%", flush=True)
    snap.opt = None
    del opt, opp, before, dl
    torch.cuda.empty_cache()
    if skipped > 0.01 * S:
        raise SystemExit(f"{skipped}/{S} bước có loss không hữu hạn, dừng lại để kiểm tra")
    m.save_pretrained(str(out / f"round{k}"))
    (out / f"round{k}" / "DONE").write_text(f"{train_sec:.1f}")
    score_round(k)
    if k and (out / f"round{k-1}").exists():
        shutil.rmtree(out / f"round{k-1}")  # chỉ giữ checkpoint mới nhất do chính script này tạo
