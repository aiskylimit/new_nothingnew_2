"""Riemannian orthogonal basis manager for FlagMRL-3.

Maintains an exact orthonormal basis U in O(d) as a persistent FP32 buffer (0 extra
optimizer parameters) and minimizes Alignment-Uniformity Spherical Distortion (AUSD)
via Riemannian gradient descent with Newton-Schulz Polar Retraction.
"""

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_MATRYOSHKA_DIMS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
VALID_U_INITS = ("warmup", "identity", "random")
VALID_U_SCHEDULERS = ("constant", "cosine")
VALID_RETRACTIONS = ("newton_schulz", "eigh")


@contextmanager
def _ieee_fp32_matmul() -> Iterator[None]:
    """Disable TF32 rounding during FP32 orthogonalization GEMMs."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@torch.no_grad()
def orthogonality_error(U: torch.Tensor) -> float:
    """Return max_{i,j} |(U^T U - I)_{i,j}| in IEEE FP32."""
    with _ieee_fp32_matmul(), torch.amp.autocast(device_type=U.device.type, enabled=False):
        U_f = U.detach().float()
        eye = torch.eye(U_f.size(1), device=U_f.device, dtype=torch.float32)
        return float((U_f.T @ U_f - eye).abs().max().item())


@torch.no_grad()
def orthogonal_distance(U: torch.Tensor, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute exact Frobenius distance ||U - R||_F (with R = I_d when reference is None)."""
    if reference is not None:
        return torch.linalg.matrix_norm(U - reference, ord="fro")
    diag = U.diagonal()
    off_diag_sq = (U.square().sum() - diag.square().sum()).clamp_min(0.0)
    return (off_diag_sq + (diag - 1.0).square().sum()).sqrt()


def polar_retraction(
    Y: torch.Tensor,
    *,
    method: str = "newton_schulz",
    step_norm_sq: Optional[torch.Tensor] = None,
    num_iters: int = 4,
) -> torch.Tensor:
    """Project full-rank matrix Y onto O(d) via Polar Retraction Y (Y^T Y)^{-1/2}."""
    with _ieee_fp32_matmul():
        if method == "newton_schulz":
            if step_norm_sq is None:
                scale = (Y.square().sum() / float(Y.size(1))).clamp_min(1.0).sqrt()
            else:
                scale = ((1.0 + step_norm_sq) / 1.5).clamp_min(1.0).sqrt()
            X = Y / scale
            for _ in range(num_iters):
                X = 1.5 * X - 0.5 * (X @ (X.T @ X))
            return X

        if method == "eigh":
            gram = 0.5 * (Y.T @ Y + (Y.T @ Y).T)
            eigvals, eigvecs = torch.linalg.eigh(gram)
            if torch.isfinite(eigvals).all() and float(eigvals[0].item()) > 1e-6:
                U_new = Y @ ((eigvecs * eigvals.rsqrt()) @ eigvecs.T)
                if torch.isfinite(U_new).all():
                    return U_new
            L, _, Vh = torch.linalg.svd(Y, full_matrices=False)
            return L @ Vh

    raise ValueError(f"Unsupported retraction '{method}'; expected one of {VALID_RETRACTIONS}.")


def resolve_dims(full_dim: int, dims: Optional[List[int]] = None) -> List[int]:
    """Validate and return strictly ascending Matryoshka dimensions ending at full_dim."""
    if isinstance(full_dim, bool) or not isinstance(full_dim, int) or full_dim < 1:
        raise ValueError("full_dim must be a positive integer.")
    candidates = [d for d in BASE_MATRYOSHKA_DIMS if d < full_dim] + [full_dim] if dims is None else list(dims)
    if not candidates or any(
        isinstance(d, bool) or not isinstance(d, int) or not 0 < d <= full_dim for d in candidates
    ):
        raise ValueError(f"Each Matryoshka dimension must be an integer in [1, {full_dim}].")
    return sorted(set(candidates + [full_dim]))


def compute_u_lr(
    step_idx: int,
    total_steps: int,
    lr_u: float,
    *,
    scheduler_type: str = "constant",
) -> float:
    """Constant (default) or zero-warmup cosine learning-rate schedule for basis U."""
    if lr_u <= 0.0 or total_steps <= 0:
        return 0.0
    if scheduler_type == "constant":
        return float(lr_u)
    if scheduler_type != "cosine":
        raise ValueError(f"Unsupported u_scheduler '{scheduler_type}'; expected one of {VALID_U_SCHEDULERS}.")
    progress = min(max(float(step_idx) / float(max(total_steps, 1)), 0.0), 1.0)
    return float(0.5 * lr_u * (1.0 + math.cos(math.pi * progress)))


def _sample_haar_orthogonal(dim: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float32))
    signs = torch.diag(R).sign()
    signs[signs == 0] = 1.0
    return (Q * signs.unsqueeze(0)).contiguous()


class FlagMRL3Basis(nn.Module):
    """Orthogonal Flag basis U in O(d) trained via Riemannian AUSD."""

    def __init__(
        self,
        dim: int,
        m_dims: List[int],
        tau: float = 0.05,
        lr_u: float = 0.2,
        eps: float = 1e-8,
        u_init: str = "warmup",
        retraction: str = "newton_schulz",
        seed: int = 42,
    ) -> None:
        super().__init__()
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 1:
            raise ValueError("dim must be a positive integer.")
        if not m_dims or sorted(set(m_dims)) != list(m_dims):
            raise ValueError("m_dims must be a non-empty strictly ascending list.")
        if any(isinstance(m, bool) or not isinstance(m, int) or not 1 <= m <= dim for m in m_dims):
            raise ValueError(f"All m_dims ({m_dims}) must be integers in [1, {dim}].")
        if not math.isfinite(tau) or tau <= 0.0:
            raise ValueError(f"tau must be positive and finite, got {tau}.")
        if not math.isfinite(lr_u) or lr_u < 0.0:
            raise ValueError(f"lr_u must be nonnegative and finite, got {lr_u}.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"eps must be positive and finite, got {eps}.")
        if u_init not in VALID_U_INITS:
            raise ValueError(f"u_init must be one of {VALID_U_INITS}, got '{u_init}'.")
        if retraction not in VALID_RETRACTIONS:
            raise ValueError(f"retraction must be one of {VALID_RETRACTIONS}, got '{retraction}'.")

        self.dim = dim
        self.m_dims = list(m_dims)
        self.ausd_dims = [m for m in self.m_dims if m < dim]
        self.tau = float(tau)
        self.lr_u = float(lr_u)
        self.eps = float(eps)
        self.u_init = u_init
        self.retraction = retraction

        init_u = _sample_haar_orthogonal(dim, seed) if u_init == "random" else torch.eye(dim, dtype=torch.float32)
        self.register_buffer("U", init_u, persistent=True)
        self.register_buffer("U_init", init_u.clone(), persistent=False)

    def _compute_ausd_terms(
        self,
        q_hat: torch.Tensor,
        p_hat: torch.Tensor,
        U_sub: torch.Tensor,
        pos_idx: torch.Tensor,
    ) -> List[torch.Tensor]:
        """Block-incremental AUSD across all truncated prefixes m_k < d."""
        B, N = q_hat.size(0), p_hat.size(0)
        row_idx = torch.arange(B, device=q_hat.device, dtype=torch.long)
        num_neg = float(max(B * N - B, 1))
        eps_sq = self.eps * self.eps

        with torch.no_grad():
            S_full = q_hat @ p_hat.T

        Y_q = q_hat @ U_sub
        Y_p = p_hat @ U_sub

        dist_terms: List[torch.Tensor] = []
        prev = 0
        dot = nq_sq = np_sq = None
        for m_k in self.ausd_dims:
            Yq_blk, Yp_blk = Y_q[:, prev:m_k], Y_p[:, prev:m_k]
            blk_dot = Yq_blk @ Yp_blk.T
            blk_nq = Yq_blk.square().sum(dim=-1, keepdim=True)
            blk_np = Yp_blk.square().sum(dim=-1, keepdim=True)
            if prev == 0:
                dot, nq_sq, np_sq = blk_dot, blk_nq, blk_np
            else:
                dot = dot + blk_dot
                nq_sq = nq_sq + blk_nq
                np_sq = np_sq + blk_np

            inv_rq = nq_sq.clamp_min(eps_sq).rsqrt()
            inv_rp = np_sq.clamp_min(eps_sq).rsqrt()
            diff = dot * (inv_rq @ inv_rp.T) - S_full

            pos_sq_sum = diff[row_idx, pos_idx].square().sum()
            neg_sq_sum = diff.square().sum() - pos_sq_sum
            dist_terms.append(0.5 * (pos_sq_sum / float(B) + neg_sq_sum / num_neg))
            prev = m_k
        return dist_terms

    @torch.no_grad()
    def evaluate_ausd(self, e_q: torch.Tensor, e_p: torch.Tensor) -> Dict[str, float]:
        """Evaluate per-dimension AUSD without updating U."""
        if not self.ausd_dims or e_q.size(0) < 2 or e_p.size(0) < 2:
            return {"ausd_mean": 0.0}
        dev = e_q.device
        pos_idx = torch.arange(e_q.size(0), device=dev, dtype=torch.long)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q_hat = F.normalize(e_q.detach().float(), p=2, dim=-1, eps=self.eps)
            p_hat = F.normalize(e_p.detach().float(), p=2, dim=-1, eps=self.eps)
            terms = self._compute_ausd_terms(q_hat, p_hat, self.U[:, : self.ausd_dims[-1]], pos_idx)
            vals = torch.stack(terms).cpu().tolist()
            out = {f"ausd_dim_{m_k}": float(v) for m_k, v in zip(self.ausd_dims, vals)}
            out["ausd_mean"] = sum(vals) / float(len(vals))
            return out

    @torch.no_grad()
    def warmup_from_embeddings(
        self,
        q_pool: torch.Tensor,
        p_pool: torch.Tensor,
        *,
        warmup_steps: int = 500,
        batch_size: int = 64,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        Warm up U starting from I_d using the same `lr_u` and `batch_size` on frozen
        pretrained pair embeddings before encoder fine-tuning begins.
        """
        if q_pool.ndim != 2 or p_pool.shape != q_pool.shape or q_pool.size(1) != self.dim or q_pool.size(0) < 2:
            raise ValueError(f"Expected matching [N>=2, {self.dim}] pair embeddings for basis warmup.")
        if warmup_steps < 1:
            raise ValueError("warmup_steps must be positive.")

        dev = self.U.device
        q_f = F.normalize(q_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)
        p_f = F.normalize(p_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)

        self.U.copy_(torch.eye(self.dim, device=dev, dtype=torch.float32))
        self.U_init.copy_(self.U)
        eval_n = min(256, q_f.size(0))
        before = self.evaluate_ausd(q_f[:eval_n], p_f[:eval_n])

        if self.lr_u > 0.0 and self.ausd_dims:
            n_pairs = q_f.size(0)
            bsz = min(max(batch_size, 2), n_pairs)
            gen = torch.Generator().manual_seed(seed)
            for _ in range(warmup_steps):
                idx = torch.randint(0, n_pairs, (bsz,), generator=gen).to(device=dev)
                self.update_basis(q_f[idx], p_f[idx], eta_u=self.lr_u)

        self.U_init.copy_(self.U)
        after = self.evaluate_ausd(q_f[:eval_n], p_f[:eval_n])
        return {
            "warmup/num_pairs": float(q_f.size(0)),
            "warmup/steps": float(warmup_steps),
            "warmup/lr_u": float(self.lr_u),
            "warmup/u_from_eye": float(orthogonal_distance(self.U).item()),
            "warmup/ausd_before": before["ausd_mean"],
            "warmup/ausd_after": after["ausd_mean"],
            "warmup/ausd_before_dim_16": before.get("ausd_dim_16", 0.0),
            "warmup/ausd_after_dim_16": after.get("ausd_dim_16", 0.0),
        }

    def update_basis(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        eta_u: Optional[float] = None,
        pos_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """One step of Riemannian SGD + Polar Retraction on AUSD (returns 0-D GPU tensors)."""
        eff_eta = float(self.lr_u if eta_u is None else eta_u)
        dev = e_q.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        eta_tensor = torch.tensor(eff_eta, device=dev, dtype=torch.float32)

        if not self.ausd_dims or e_q.size(0) < 2 or e_p.size(0) < 2:
            return {
                "ausd/eta_u": eta_tensor,
                "ausd/u_delta": zero,
                "ausd/u_from_eye": orthogonal_distance(self.U),
                "ausd/u_from_init": orthogonal_distance(self.U, self.U_init),
            }

        B = e_q.size(0)
        if pos_idx is None:
            pos_idx = torch.arange(B, device=dev, dtype=torch.long)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            with torch.no_grad():
                q_hat = F.normalize(e_q.detach().float(), p=2, dim=-1, eps=self.eps)
                p_hat = F.normalize(e_p.detach().float(), p=2, dim=-1, eps=self.eps)

            m_max = self.ausd_dims[-1]
            if eff_eta > 0.0:
                with torch.enable_grad():
                    U_sub = self.U[:, :m_max].detach().clone().requires_grad_(True)
                    dist_terms = self._compute_ausd_terms(q_hat, p_hat, U_sub, pos_idx)
                    loss_ausd = torch.stack(dist_terms).mean()
                    (H_sub,) = torch.autograd.grad(loss_ausd, U_sub)

                with torch.no_grad():
                    ut_h = self.U.T @ H_sub
                    sym = torch.zeros((self.dim, self.dim), device=dev, dtype=torch.float32)
                    sym[:, :m_max] = 0.5 * ut_h
                    sym[:m_max, :] = sym[:m_max, :] + 0.5 * ut_h.T
                    G = -(self.U @ sym)
                    G[:, :m_max] = G[:, :m_max] + H_sub

                    grad_norm_sq = G.square().sum()
                    Y = self.U - eff_eta * G
                    U_new = polar_retraction(
                        Y, method=self.retraction, step_norm_sq=(eff_eta * eff_eta) * grad_norm_sq
                    )
                    U_next = torch.where(torch.isfinite(U_new).all(), U_new, self.U)
                    u_delta = (U_next - self.U).norm(p="fro")
                    self.U.copy_(U_next)
                    grad_norm = grad_norm_sq.sqrt()
                    loss_ausd = loss_ausd.detach()
                    dist_terms = [t.detach() for t in dist_terms]
            else:
                with torch.no_grad():
                    dist_terms = self._compute_ausd_terms(q_hat, p_hat, self.U[:, :m_max], pos_idx)
                    loss_ausd = torch.stack(dist_terms).mean()
                    grad_norm = zero
                    u_delta = zero

            logs: Dict[str, torch.Tensor] = {
                "ausd/eta_u": eta_tensor,
                "ausd/loss": loss_ausd,
                "ausd/grad_norm_u": grad_norm,
                "ausd/u_delta": u_delta,
                "ausd/u_from_eye": orthogonal_distance(self.U),
                "ausd/u_from_init": orthogonal_distance(self.U, self.U_init),
            }
            for m_k, dist_k in zip(self.ausd_dims, dist_terms):
                logs[f"ausd/loss_dim_{m_k}"] = dist_k
            return logs

    def compute_encoder_loss(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        pos_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Block-incremental multilevel InfoNCE loss w.r.t. encoder embeddings with frozen U."""
        B = e_q.size(0)
        if pos_idx is None:
            pos_idx = torch.arange(B, device=e_q.device, dtype=torch.long)

        with torch.amp.autocast(device_type=e_q.device.type, enabled=False):
            q_f = e_q.float()
            p_f = e_p.float()
            U_const = self.U.detach()
            if U_const.device != q_f.device or U_const.dtype != torch.float32:
                U_const = U_const.to(device=q_f.device, dtype=torch.float32)

            z_q = q_f @ U_const
            z_p = p_f @ U_const

            inv_tau = 1.0 / self.tau
            eps_sq = self.eps * self.eps
            loss_total = torch.zeros((), device=q_f.device, dtype=torch.float32)
            logs: Dict[str, torch.Tensor] = {}

            prev = 0
            dot = nq_sq = np_sq = None
            for m_k in self.m_dims:
                zq_blk, zp_blk = z_q[:, prev:m_k], z_p[:, prev:m_k]
                blk_dot = zq_blk @ zp_blk.T
                blk_nq = zq_blk.square().sum(dim=-1, keepdim=True)
                blk_np = zp_blk.square().sum(dim=-1, keepdim=True)
                if prev == 0:
                    dot, nq_sq, np_sq = blk_dot, blk_nq, blk_np
                else:
                    dot = dot + blk_dot
                    nq_sq = nq_sq + blk_nq
                    np_sq = np_sq + blk_np

                inv_rq = nq_sq.clamp_min(eps_sq).rsqrt()
                inv_rp = np_sq.clamp_min(eps_sq).rsqrt()
                logits = (dot * (inv_rq @ inv_rp.T)) * inv_tau
                loss_k = F.cross_entropy(logits, pos_idx)
                loss_total = loss_total + loss_k
                logs[f"enc/nce_dim_{m_k}"] = loss_k.detach()
                prev = m_k

            logs["enc/loss_total"] = loss_total.detach()
        return loss_total, logs

    def project(self, embeddings: torch.Tensor, target_dim: Optional[int] = None) -> torch.Tensor:
        """Project and L2-normalize embeddings onto prefix target_dim (raw normalized at full_dim)."""
        if target_dim is None or target_dim == self.dim:
            return F.normalize(embeddings, p=2, dim=-1, eps=self.eps)
        if isinstance(target_dim, bool) or not isinstance(target_dim, int) or not 1 <= target_dim <= self.dim:
            raise ValueError(f"target_dim must be an integer in [1, {self.dim}].")
        V_k = self.U[:, :target_dim].detach().to(device=embeddings.device, dtype=embeddings.dtype)
        return F.normalize(embeddings @ V_k, p=2, dim=-1, eps=self.eps)
