"""AROT có trọng số: phần nào trong phân phối token kế tiếp của chính model là SAI so với dữ liệu, và nên chuyển sang đâu.

Giữ khung của thầy: chỉ dùng hàng thật, không sinh hàng, phủ định phân phối token kế tiếp pi_k của đối thủ đóng băng, chi phí C của công thức (5).
Khác loss (14): số hạng phủ định sum_v pi_k(v) rho(v) đẩy đều mọi token, kể cả token hợp lý. Ở đây, tại mỗi token của một ô:

  c(v)  đếm có trọng số: các hàng train giống phần ngữ cảnh đã đọc (không tính chính hàng này), có cùng các token đầu ô, viết tiếp token v
  n     tổng của c, tức lượng bằng chứng
  P     = (c + kappa pi_k) / (n + kappa)      ít bằng chứng thì P = pi_k, không đẩy gì
  dư    = (pi_k - P)+ , thiếu = (P - pi_k)+   hai phần có cùng khối lượng
  Q     = pi_k - (dư chuyển đi) + (thiếu nhận về), lượng chuyển nhân với chi phí C giữa hai token: sai gần thì chuyển ít, sai xa thì chuyển nhiều
  loss  = KL(Q || pi)                         lực lên logit là pi - Q: tự dừng khi đã chuyển đủ

Trọng số đều là số thực liên tục, không có ngưỡng bật tắt. Không dùng nhãn hay hàng test.
"""
import numpy as np
import torch

END, PAD, MAX_LEN = -2, -1, 12  # chỉ xét 12 token đầu của ô; văn bản dài hơn thì phần sau không có bằng chứng


def mutual_information(codes):
    """MI giữa mọi cặp cột (đã trừ phần lệch do ít hàng), rồi chuẩn hoá mỗi dòng có tổng d - 1."""
    R, d = codes.shape
    size = codes.max(0) + 1
    H = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            joint = np.unique(codes[:, i].astype(np.int64) * size[j] + codes[:, j], return_counts=True)[1] / R
            a, b = (np.bincount(codes[:, q]) / R for q in (i, j))
            ent = [-(p[p > 0] * np.log(p[p > 0])).sum() for p in (a, b, joint)]
            H[i, j] = H[j, i] = max(0.0, ent[0] + ent[1] - ent[2] - ((a > 0).sum() - 1) * ((b > 0).sum() - 1) / (2 * R))
    return H / np.maximum(H.sum(1, keepdims=True), 1e-9) * max(1, d - 1)


class Evidence:
    def __init__(self, ds, df, dev, vocab, k=20, rho=0.8):
        """ds: AnoLLMDataset đã prepare (lấy đúng token mà model thấy); df: đúng các hàng train đó."""
        self.dev, self.vocab, (self.R, self.d) = dev, vocab, df.shape
        self.cells = []
        for j in range(self.d):
            toks = [ds.processed_data[r][j] for r in range(self.R)]
            L = min(MAX_LEN, max(map(len, toks)) + 1)
            a = np.full((self.R, L), PAD, np.int64)
            for r, t in enumerate(toks):
                t = (list(t) + [END])[:L]
                a[r, :len(t)] = t
            self.cells.append(torch.from_numpy(a).to(dev))
        codes, value, self.numeric = [], [], []
        for c in df.columns:
            num = str(df[c].dtype).startswith(("float", "int", "uint"))
            x = df[c].to_numpy(float) if num else np.zeros(self.R)
            x = np.nan_to_num(x, nan=1e3)  # ô trống: xa mọi giá trị thật, trùng với ô trống khác
            code = np.clip(np.round(x / 0.5), -7, 7).astype(int) + 7 if num else df[c].astype(str).to_numpy()
            codes.append(np.unique(code, return_inverse=True)[1])
            value.append(x)
            self.numeric.append(num)
        codes = np.stack(codes, 1)
        self.code, self.value = torch.from_numpy(codes).to(dev), torch.from_numpy(np.stack(value, 1)).float().to(dev)
        self.is_num = torch.tensor(self.numeric, device=dev)
        self.mi = torch.from_numpy(mutual_information(codes)).float().to(dev)
        self.k, self.rho = k, rho

    def distances(self, rows, ctx):
        """rows [B], ctx [B, d] (cột đã đọc) -> khoảng cách từng cột [B, R, d], cột chưa đọc là 0."""
        dv = 1 - torch.exp(-(self.value[rows][:, None] - self.value[None]).abs())  # cột đã chuẩn hoá: lệch 0,1 -> 0,1; lệch 1 -> 0,63
        dc = (self.code[rows][:, None] != self.code[None]).float()
        return torch.where(self.is_num, dv, dc) * ctx[:, None].float()

    def weights(self, D, rows, ctx, j, k, rho):
        """Trọng số của mọi hàng train làm bằng chứng cho cột j. Bán kính = khoảng cách tới hàng gần thứ k. Chưa đọc cột nào thì mọi hàng như nhau."""
        dist = (1 - rho) * D.sum(-1) / ctx.sum(1).clamp(min=1)[:, None] + rho * (D @ self.mi[j]) / max(1, self.d - 1)
        me = torch.arange(len(rows), device=self.dev)
        far = dist.clone()
        far[me, rows] = float("inf")
        radius = far.topk(min(k, self.R - 1), largest=False).values[:, -1:].clamp(min=1e-3)
        w = torch.where(ctx.any(1)[:, None], torch.exp(-2 * (dist / radius) ** 2), torch.ones_like(dist))
        w[me, rows] = 0.0
        return w

    def prefix(self, j, Y):
        """Hàng train nào có cùng các token đứng trước trong ô. Y [B, L] -> [B, R, L]."""
        same = (self.cells[j][None] == Y[:, None]).float()
        return torch.cat([torch.ones_like(same[..., :1]), same[..., :-1].cumprod(-1)], -1) * (self.cells[j][None] != PAD)

    def true_tokens(self, rows, j):
        return self.cells[j][rows]

    @torch.no_grad()
    def counts(self, rows, start, end, cols, sep):
        """rows [B]: chỉ số hàng train; start, end, cols [B, d]: vị trí nhãn của từng ô theo thứ tự đọc; sep [B, d]: token kết thúc ô (dấu phẩy hoặc hết câu).

        Trả về (hàng trong batch, vị trí nhãn, c [P, V], n [P]) cho mọi token của ô còn trong MAX_LEN và có bằng chứng.
        """
        B, dev = len(rows), self.dev
        order = torch.zeros(B, self.d, dtype=torch.long, device=dev).scatter_(1, cols, torch.arange(self.d, device=dev).expand(B, -1))
        out = []
        for j in range(self.d):
            at = order[:, j:j + 1]
            ctx = order < at
            w = self.weights(self.distances(rows, ctx), rows, ctx, j, self.k, self.rho)
            Y, V = self.true_tokens(rows, j), self.cells[j]
            L = V.shape[1]
            wt = (w[..., None] * self.prefix(j, Y)).transpose(1, 2)  # [B, L, R]
            nxt = V.T[None].expand(B, -1, -1)
            nxt = torch.where(nxt == END, sep.gather(1, at)[:, :, None], nxt).clamp(min=0)
            pos = start.gather(1, at) + torch.arange(L, device=dev)
            n = wt.sum(-1)
            use = (pos < end.gather(1, at)) & (Y != PAD) & (n > 1e-6)
            b, l = use.nonzero(as_tuple=True)
            if len(b):
                c = torch.zeros(len(b), self.vocab, device=dev).scatter_add_(1, nxt[b, l], wt[b, l])
                out.append((b, pos[b, l], c, n[b, l]))
        if not out:
            return None
        return tuple(torch.cat(x) for x in zip(*out))


def move_target(pk, c, n, kappa, emb):
    """Q và các số đo. pk [P, V]: xác suất của đối thủ. Dư và thiếu nằm ở các token khác nhau nên C(v, u) = 1/2 + 1/4 (1 - cos)."""
    P = (c + kappa * pk) / (n + kappa)[:, None]
    over, under = (pk - P).clamp(min=0), (P - pk).clamp(min=0)
    s = over.sum(1, keepdim=True).clamp(min=1e-12)
    # kế hoạch chuyển T(v, u) = dư(v) thiếu(u) / s; lượng thật sự chuyển là T(v, u) C(v, u), nên không bao giờ vượt phần dư hay phần thiếu
    out = over * (0.75 - 0.25 * (under / s) @ emb @ emb.T)
    inn = under * (0.75 - 0.25 * (over / s) @ emb @ emb.T)
    return (pk - out + inn).clamp(min=0), out, inn


def push_loss(lp, lq, ev, kappa, emb):
    """KL(Q || pi) từng token, nhân n / (n + 1): gần như không có hàng nào làm chứng thì bỏ qua token đó. lp, lq [P, V]: log xác suất của model và đối thủ."""
    c, n = ev
    with torch.no_grad():
        Q, out, inn = move_target(lq.exp(), c, n, kappa, emb)
        logq = Q.clamp(min=1e-30).log()
        u = n / (n + 1)
    return u * (Q * (logq - lp)).sum(-1), out, inn, u
