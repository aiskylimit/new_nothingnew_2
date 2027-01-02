"""Khoảng cách tới hàng xóm trong tập train. Không có gì để học, không dùng nhãn hay hàng test.

Khoảng cách hai hàng = trung bình trên các cột, mỗi cột nằm trong [0, 1]:
  số     1 - exp(-|a - b|), cột đã chuẩn hoá;  một bên trống hay không đọc được thành số: 1;  cả hai trống: 0
  nhãn   0 nếu giống, 1 nếu khác
  chữ    1 - cosine TF-IDF (chỉ các cột mà DiSPaT khai báo là văn bản)
Điểm hàng xóm của một hàng = trung bình khoảng cách tới k hàng train gần nhất.
"""
import numpy as np
import torch


def text(v):
    """Đúng chuỗi mà model thấy ở một ô."""
    s = "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()
    return s or "None"


def number(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


class Neighbours:
    def __init__(self, df, textual, dev, k=5):
        self.dev, self.k, self.R = dev, min(k, len(df) - 1), len(df)
        self.cols = [(c, "chữ" if c in textual else "số" if str(df[c].dtype).startswith(("float", "int", "uint")) else "nhãn") for c in df.columns]
        self.num = [c for c, t in self.cols if t == "số"]
        self.cat = [c for c, t in self.cols if t == "nhãn"]
        self.code = {c: {s: i for i, s in enumerate(dict.fromkeys(map(text, df[c])))} for c in self.cat}
        self.tfidf = {}
        for c, t in self.cols:
            if t == "chữ":
                from sklearn.feature_extraction.text import TfidfVectorizer
                v = TfidfVectorizer(sublinear_tf=True)
                try:
                    self.tfidf[c] = (v, v.fit_transform(map(text, df[c])).T.tocsr())
                except ValueError:  # cột không có từ nào: bỏ qua
                    pass
        self.train = self.encode(df)
        self.loo = self.distance(df, np.arange(self.R))  # hàng train, không tính chính nó
        self.sorted = np.sort(self.loo)

    def encode(self, df):
        x = np.array([[number(v) for v in df[c]] for c in self.num], dtype=np.float32).reshape(len(self.num), len(df)).T
        c = np.array([[self.code[q].get(text(v), -1) for v in df[q]] for q in self.cat], dtype=np.int64).reshape(len(self.cat), len(df)).T
        return torch.from_numpy(x.copy()).to(self.dev), torch.from_numpy(c.copy()).to(self.dev)

    def distance(self, df, skip=None, chunk=128):
        return self.nearest(df, skip, chunk)[0]

    def nearest(self, df, skip=None, chunk=128, use=None, each=False):
        """(khoảng cách trung bình tới k hàng train gần nhất, chỉ số k hàng đó, gần nhất đứng đầu).
        use[i, j] = False: bỏ cột j khi so hàng i. each: trả về khoảng cách tới từng hàng xóm [số hàng, k] thay cho trung bình.
        skip[i]: hàng train không được tính là hàng xóm của hàng i (chính nó, hoặc hàng gốc của hàng giả)."""
        (x, c), (X, Y), out, who = self.encode(df), self.train, [], []
        words = {q: v.transform(map(text, df[q])) for q, (v, _) in self.tfidf.items()}
        for a in range(0, len(df), chunk):
            p, n = x[a:a + chunk, None], len(df.iloc[a:a + chunk])
            d = torch.zeros(n, self.R, device=self.dev)
            w = None if use is None else torch.as_tensor(np.asarray(use[a:a + chunk]), dtype=torch.float32, device=self.dev)
            on = lambda t: 1.0 if w is None else w[:, None, [j for j, (_, q) in enumerate(self.cols) if q == t]]  # noqa: E731, B023
            if self.num:
                lost, lost2 = p.isnan(), X[None].isnan()
                d += torch.where(lost | lost2, (lost != lost2).float(), 1 - torch.exp(-(p - X[None]).abs())).mul(on("số")).sum(-1)
            if self.cat:
                d += (c[a:a + chunk, None] != Y[None]).float().mul(on("nhãn")).sum(-1)
            for q, (_, M) in self.tfidf.items():
                e = 1 - torch.from_numpy((words[q][a:a + chunk] @ M).toarray().astype(np.float32)).to(self.dev)
                d += e if w is None else e * w[:, [c for c, _ in self.cols].index(q)][:, None]
            if skip is not None:
                d[torch.arange(n, device=self.dev), torch.as_tensor(np.asarray(skip[a:a + chunk]), device=self.dev)] = float("inf")
            v, i = d.topk(self.k, largest=False)
            out.append((v if each else v.mean(1)).cpu() / len(self.cols))
            who.append(i.cpu())
        return torch.cat(out).double().numpy(), torch.cat(who).numpy()

    def rank(self, d):
        """Tỉ lệ hàng train có điểm hàng xóm nhỏ hơn d (hoà tính một nửa). 0: nằm giữa đám đông, 1: xa hơn mọi hàng thật."""
        d = np.round(d, 6)
        s = np.round(self.sorted, 6)
        return (np.searchsorted(s, d, "left") + np.searchsorted(s, d, "right")) / (2 * len(s))


def spread(v):
    """Độ rộng thường gặp, không bị vài giá trị rất lớn kéo lệch."""
    v = np.asarray(v, float)
    return max((np.quantile(v, .75) - np.quantile(v, .25)) / 1.349, 0.1 * v.std(), 1e-6)
