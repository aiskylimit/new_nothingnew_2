"""Loss AROT ở từng vị trí token. lp, lq: log xác suất [N, V] của model đang train và của đối thủ đóng băng."""
import torch


def cost_rows(y, emb, kind="pdf"):
    """C(y, .) theo công thức (5): 1/2*1{u!=v} + 1/4*(1 - cos). kind='flat': chi phí phẳng 1{u!=v} để đối chứng hình học."""
    if kind == "flat":
        c = torch.ones(len(y), emb.shape[0], device=emb.device)
    else:
        c = 0.5 + 0.25 * (1 - emb[y] @ emb.T)
    return c.scatter(1, y[:, None], 0.0)


def arot_loss(lp, lq, y, cost, beta, original=False):
    """original=True: loss (14) trong bản thảo. False: bản sửa, bỏ số hạng sum_v pi_k(v) rho(v).

    Chia cho beta để độ lớn gradient bằng SFT; nghiệm tối ưu không đổi.
    Trả về loss từng token và token v đạt max.
    """
    rho = beta * (lp - lq)
    val, v = (-rho - cost).max(-1)
    if original:
        val = val + (lq.exp() * rho).sum(-1)
    return val / beta, v
