"""Riemannian Flag-Manifold orthogonal basis manager for FlagMRL-3.

Maintains an exact orthonormal basis U in O(d) as a persistent FP32 buffer (0 extra
optimizer parameters) representing a point [U] on the Flag Manifold
Fl(m_1, ..., m_{K-1}; d) = O(d) / (O(m_1) x O(m_2 - m_1) x ... x O(d - m_{K-1})).

Supports:
- Basis initializations:
  * `contrastive`: Closed-form Ky Fan Contrastive Spectral Flag from centered positive-pair
    cross-covariance C_contrast = E[(q - e_bar)(p - e_bar)^T]_sym (dense LayerNorm mixing
    + optimal supervised contrastive ordering at t=0, zero hyperparameters).
  * `contrastive_iso`: Subspace-Isotropic Contrastive Flag — applies intra-subspace Haar
    orthogonal mixing Q_r inside the leading r semantic modes of C_contrast, preserving the
    exact denoised semantic subspace for dims >= r while delocalizing low-dim prefixes (< r).
  * `srht`: Subsampled/Structured Randomized Hadamard-style Transform (Randomized DCT-II:
    D_1 @ H_DCT @ D_2 with random Rademacher signs D_1, D_2), optimal entry incoherence <= sqrt(2/d)
    without local channel correlation, 0 data pass.
  * `dct`: Deterministic Orthonormal DCT-II (optimally incoherent O(1/sqrt(d)) mixing, 0 data pass).
  * `random`: Haar-uniform random orthogonal matrix.
  * `warmup`: Pre-training Riemannian AUSD warmup from I_d.
  * `identity`: Standard identity basis I_d.
- Joint Flag-Manifold Riemannian optimization on L_flag(U) = L_NCE(U) + lambda_ausd * L_AUSD(U)
  with exact horizontal tangent projection, body-frame Riemannian RMS-Momentum in so(d),
  and 4-step IEEE-FP32 Newton-Schulz Polar Retraction.
"""

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_MATRYOSHKA_DIMS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
VALID_U_INITS = ("contrastive", "contrastive_iso", "srht", "dct", "random", "warmup", "identity")
VALID_U_SCHEDULERS = ("coupled", "cosine", "constant")
VALID_RETRACTIONS = ("newton_schulz", "eigh")
VALID_REG_TYPES = ("ausd", "ausd_joint", "rsd", "none")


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
            gram = Y.T @ Y
            gram = 0.5 * (gram + gram.T)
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
    scheduler_type: str = "coupled",
    encoder_lr_scale: float = 1.0,
) -> float:
    """Learning-rate schedule for basis U (coupled to encoder schedule, cosine, or constant)."""
    if lr_u <= 0.0 or total_steps <= 0:
        return 0.0
    if scheduler_type == "coupled":
        return float(lr_u * encoder_lr_scale)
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


def _build_dct_orthogonal(dim: int) -> torch.Tensor:
    """
    Deterministic Orthonormal DCT-II matrix in O(d) with optimal entry incoherence <= sqrt(2/d).
    Column 0 is the constant vector (1/sqrt(d)); reversing or shifting columns places non-DC
    oscillatory basis vectors first so constant LayerNorm bias does not dominate dim 0.
    """
    n = torch.arange(dim, dtype=torch.float64).unsqueeze(1)  # (d, 1)
    k = torch.arange(dim, dtype=torch.float64).unsqueeze(0)  # (1, d)
    mat = torch.cos(math.pi * (n + 0.5) * k / float(dim))
    scale = torch.full((1, dim), math.sqrt(2.0 / float(dim)), dtype=torch.float64)
    scale[0, 0] = math.sqrt(1.0 / float(dim))
    U_dct = (mat * scale).to(dtype=torch.float32)
    # Move DC column (k=0) to the last column so prefix [:16] starts with zero-sum contrast modes.
    perm = list(range(1, dim)) + [0]
    return U_dct[:, perm].contiguous()


def _build_srht_orthogonal(dim: int, seed: int) -> torch.Tensor:
    """
    Randomized Orthonormal DCT-II (SRHT / Fast Johnson-Lindenstrauss orthogonal basis):
        U_0 = D_1 @ H_DCT @ D_2
    where D_1, D_2 are diagonal Rademacher (+/-1) sign matrices and H_DCT is the orthonormal DCT-II matrix.
    Eliminates local channel correlation of plain DCT-II while preserving optimal incoherence <= sqrt(2/d).
    """
    gen = torch.Generator().manual_seed(seed)
    d1 = torch.where(torch.randint(0, 2, (dim, 1), generator=gen) == 0, -1.0, 1.0).to(dtype=torch.float32)
    d2 = torch.where(torch.randint(0, 2, (1, dim), generator=gen) == 0, -1.0, 1.0).to(dtype=torch.float32)
    U_dct = _build_dct_orthogonal(dim)
    return (d1 * U_dct * d2).contiguous()


class FlagMRL3Basis(nn.Module):
    """
    Orthogonal Flag basis U in O(d) updated via Riemannian optimization on
    L_flag(U) = L_NCE(U) + lambda_ausd * L_AUSD(U).
    """

    def __init__(
        self,
        dim: int,
        m_dims: List[int],
        tau: float = 0.05,
        lr_u: float = 0.02,
        reg_type: str = "ausd",
        lambda_ausd: float = 0.0,
        lambda_rsd: float = 0.0,
        rsd_temp: float = 0.1,
        beta1_u: float = 0.9,
        beta2_u: float = 0.999,
        eps: float = 1e-8,
        u_init: str = "contrastive",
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
        if reg_type not in VALID_REG_TYPES:
            raise ValueError(f"reg_type must be one of {VALID_REG_TYPES}, got '{reg_type}'.")
        if not math.isfinite(lambda_ausd) or lambda_ausd < 0.0:
            raise ValueError(f"lambda_ausd must be nonnegative and finite, got {lambda_ausd}.")
        if not math.isfinite(lambda_rsd) or lambda_rsd < 0.0:
            raise ValueError(f"lambda_rsd must be nonnegative and finite, got {lambda_rsd}.")
        if not math.isfinite(rsd_temp) or rsd_temp <= 0.0:
            raise ValueError(f"rsd_temp must be positive and finite, got {rsd_temp}.")
        if not (0.0 <= beta1_u < 1.0 and 0.0 <= beta2_u < 1.0):
            raise ValueError("beta1_u and beta2_u must lie in [0, 1).")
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
        self.reg_type = reg_type
        self.lambda_ausd = float(lambda_ausd)
        self.lambda_rsd = float(lambda_rsd)
        self.rsd_temp = float(rsd_temp)
        self.beta1_u = float(beta1_u)
        self.beta2_u = float(beta2_u)
        self.eps = float(eps)
        self.u_init = u_init
        self.retraction = retraction

        # Precompute block boundaries for exact Flag Manifold horizontal tangent projection.
        self._flag_blocks: List[Tuple[int, int]] = []
        prev = 0
        for m_k in self.m_dims:
            self._flag_blocks.append((prev, m_k))
            prev = m_k

        if u_init == "random":
            init_u = _sample_haar_orthogonal(dim, seed)
        elif u_init == "srht":
            init_u = _build_srht_orthogonal(dim, seed)
        elif u_init == "dct":
            init_u = _build_dct_orthogonal(dim)
        else:
            init_u = torch.eye(dim, dtype=torch.float32)

        self.register_buffer("U", init_u, persistent=True)
        self.register_buffer("U_init", init_u.clone(), persistent=False)
        # Body-frame Riemannian RMS-Momentum states (skew-symmetric horizontal M, scalar V, step counter).
        self.register_buffer("M_skew", torch.zeros(dim, dim, dtype=torch.float32), persistent=False)
        self.register_buffer("V_rms", torch.zeros((), dtype=torch.float32), persistent=False)
        self._u_step_count: int = 0

    def _project_flag_horizontal(self, H: torch.Tensor) -> torch.Tensor:
        """
        Compute the canonical horizontal Riemannian gradient Omega = pi_Fl(skew(U^T H))
        in body coordinates so(d) for the Flag Manifold Fl(m_1, ..., m_{K-1}; d).
        Zeroing intra-block diagonal blocks removes gauge-redundant rotations within each block.
        """
        ut_h = self.U.T @ H
        omega = 0.5 * (ut_h - ut_h.T)
        for s_beg, s_end in self._flag_blocks:
            omega[s_beg:s_end, s_beg:s_end] = 0.0
        return omega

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
    def fit_contrastive_spectral(
        self,
        q_pool: torch.Tensor,
        p_pool: torch.Tensor,
        *,
        iso_rank: int = 0,
        seed: int = 42,
    ) -> Dict[str, float]:
        """
        Closed-form Ky Fan Contrastive Spectral Flag Initialization.

        Computes the centered symmetric positive-pair cross-covariance:
            C_contrast = (1 / 2N) sum_i [(q_i - e_bar)(p_i - e_bar)^T + (p_i - e_bar)(q_i - e_bar)^T]
                       = 0.25 * (Sigma_between - Sigma_within)
        on L2-normalized embeddings, and sets U_0 to its eigenvectors in descending eigenvalue order.
        When `iso_rank > 0` (`contrastive_iso`), applies an intra-subspace Haar rotation Q_r in O(r)
        inside the leading `r = min(iso_rank, d)` semantic eigenvectors:
            U_0[:, :r] = V_spec[:, :r] @ Q_r,   U_0[:, r:] = V_spec[:, r:].
        This preserves span(U_0[:, :m]) = span(V_spec[:, :m]) for all m >= r while isotropically
        delocalizing prefixes m < r across the entire r-dim denoised semantic subspace.
        """
        if q_pool.ndim != 2 or p_pool.shape != q_pool.shape or q_pool.size(1) != self.dim or q_pool.size(0) < 2:
            raise ValueError(f"Expected matching [N>=2, {self.dim}] pair embeddings for contrastive spectral init.")
        if iso_rank < 0:
            raise ValueError(f"iso_rank must be >= 0, got {iso_rank}.")

        dev = self.U.device
        with _ieee_fp32_matmul(), torch.amp.autocast(device_type=dev.type, enabled=False):
            q_hat = F.normalize(q_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)
            p_hat = F.normalize(p_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)
            mean_vec = 0.5 * (q_hat.mean(dim=0, keepdim=True) + p_hat.mean(dim=0, keepdim=True))
            qc = q_hat - mean_vec
            pc = p_hat - mean_vec

            n = float(q_hat.size(0))
            cross = (qc.T @ pc) / n
            C_contrast = 0.5 * (cross + cross.T)
            eigvals, eigvecs = torch.linalg.eigh(C_contrast)
            eigvals = eigvals.flip(0)
            U_spec = eigvecs.flip(1).contiguous()
            # Canonicalize column signs for determinism.
            signs = torch.where(U_spec.diagonal() >= 0, 1.0, -1.0)
            U_spec = (U_spec * signs.unsqueeze(0)).contiguous()

            r = min(int(iso_rank), self.dim)
            if r > 1:
                Q_r = _sample_haar_orthogonal(r, seed).to(device=dev, dtype=torch.float32)
                U_spec = U_spec.clone()
                U_spec[:, :r] = U_spec[:, :r] @ Q_r

            U_spec = polar_retraction(
                U_spec, method="newton_schulz", step_norm_sq=torch.zeros((), device=dev, dtype=torch.float32), num_iters=2
            )

            self.U.copy_(U_spec)
            self.U_init.copy_(U_spec)
            self.M_skew.zero_()
            self.V_rms.zero_()
            self._u_step_count = 0

            pos_eigs = eigvals.clamp_min(0.0)
            pos_sum = float(pos_eigs.sum().item())
            cum_pos = (torch.cumsum(pos_eigs, dim=0) / max(pos_sum, 1e-12)) if pos_sum > 0 else torch.zeros_like(eigvals)
            max_abs_entry = float(U_spec.abs().max().item())
            stats: Dict[str, float] = {
                "init/num_pairs": n,
                "init/iso_rank": float(r),
                "init/u_from_eye": float(orthogonal_distance(self.U).item()),
                "init/coherence_max_entry": max_abs_entry,
                "init/top_eigval": float(eigvals[0].item()),
                "init/min_eigval": float(eigvals[-1].item()),
                "init/pos_eig_frac_d16": float(cum_pos[min(15, self.dim - 1)].item()),
                "init/pos_eig_frac_d64": float(cum_pos[min(63, self.dim - 1)].item()),
            }
            return stats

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
        """Ablation initializer: pre-training Riemannian AUSD warmup starting from I_d."""
        if q_pool.ndim != 2 or p_pool.shape != q_pool.shape or q_pool.size(1) != self.dim or q_pool.size(0) < 2:
            raise ValueError(f"Expected matching [N>=2, {self.dim}] pair embeddings for basis warmup.")
        dev = self.U.device
        q_f = F.normalize(q_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)
        p_f = F.normalize(p_pool.detach().to(device=dev, dtype=torch.float32), p=2, dim=-1, eps=self.eps)

        self.U.copy_(torch.eye(self.dim, device=dev, dtype=torch.float32))
        self.U_init.copy_(self.U)
        if self.ausd_dims:
            n_pairs = q_f.size(0)
            bsz = min(max(batch_size, 2), n_pairs)
            gen = torch.Generator().manual_seed(seed)
            m_max = self.ausd_dims[-1]
            pos_idx = torch.arange(bsz, device=dev, dtype=torch.long)
            for _ in range(warmup_steps):
                idx = torch.randint(0, n_pairs, (bsz,), generator=gen).to(device=dev)
                with torch.enable_grad():
                    U_sub = self.U[:, :m_max].detach().clone().requires_grad_(True)
                    loss_a = torch.stack(self._compute_ausd_terms(q_f[idx], p_f[idx], U_sub, pos_idx)).mean()
                    (H_sub,) = torch.autograd.grad(loss_a, U_sub)
                H_full = torch.zeros_like(self.U)
                H_full[:, :m_max] = H_sub
                omega = self._project_flag_horizontal(H_full)
                G = self.U @ omega
                gnorm_sq = G.square().sum()
                U_new = polar_retraction(self.U - 0.2 * G, method=self.retraction, step_norm_sq=0.04 * gnorm_sq)
                self.U.copy_(torch.where(torch.isfinite(U_new).all(), U_new, self.U))

        self.U_init.copy_(self.U)
        self.M_skew.zero_()
        self.V_rms.zero_()
        self._u_step_count = 0
        return {"init/num_pairs": float(q_f.size(0)), "init/u_from_eye": float(orthogonal_distance(self.U).item())}

    def compute_encoder_loss(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        pos_idx: Optional[torch.Tensor] = None,
        *,
        require_u_grad: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Block-incremental multilevel InfoNCE loss across m_dims.
        When `require_u_grad=True`, projects through a leaf clone `U_leaf` with requires_grad=True
        so the single encoder `.backward()` simultaneously computes d(L_NCE)/dU for free.
        """
        B = e_q.size(0)
        if pos_idx is None:
            pos_idx = torch.arange(B, device=e_q.device, dtype=torch.long)

        with torch.amp.autocast(device_type=e_q.device.type, enabled=False):
            q_f = e_q.float()
            p_f = e_p.float()
            U_base = self.U.detach()
            if U_base.device != q_f.device or U_base.dtype != torch.float32:
                U_base = U_base.to(device=q_f.device, dtype=torch.float32)

            U_leaf = U_base.clone().requires_grad_(True) if require_u_grad else None
            U_use = U_leaf if U_leaf is not None else U_base

            z_q = q_f @ U_use
            z_p = p_f @ U_use

            inv_tau = 1.0 / self.tau
            eps_sq = self.eps * self.eps
            loss_nce_total = torch.zeros((), device=q_f.device, dtype=torch.float32)
            logs: Dict[str, torch.Tensor] = {}

            use_rsd = self.reg_type == "rsd" and self.lambda_rsd > 0.0 and len(self.ausd_dims) > 0
            use_ausd_joint = self.reg_type == "ausd_joint" and self.lambda_ausd > 0.0 and len(self.ausd_dims) > 0
            collect_cos = use_rsd or use_ausd_joint
            prefix_cos_list: List[torch.Tensor] = []
            cos_full: Optional[torch.Tensor] = None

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
                cos_k = dot * (inv_rq @ inv_rp.T)
                logits = cos_k * inv_tau
                loss_k = F.cross_entropy(logits, pos_idx)
                loss_nce_total = loss_nce_total + loss_k
                logs[f"enc/nce_dim_{m_k}"] = loss_k.detach()
                if collect_cos:
                    if m_k < self.dim:
                        prefix_cos_list.append(cos_k)
                    else:
                        cos_full = cos_k
                prev = m_k

            loss_rsd = torch.zeros((), device=q_f.device, dtype=torch.float32)
            loss_ausd_joint = torch.zeros((), device=q_f.device, dtype=torch.float32)
            loss_total = loss_nce_total

            if collect_cos and prefix_cos_list:
                if cos_full is None:
                    with torch.no_grad():
                        q_hat_full = F.normalize(q_f.detach(), p=2, dim=-1, eps=self.eps)
                        p_hat_full = F.normalize(p_f.detach(), p=2, dim=-1, eps=self.eps)
                        cos_full = q_hat_full @ p_hat_full.T
                cos_teacher = cos_full.detach()
                if use_rsd:
                    inv_td = 1.0 / self.rsd_temp
                    with torch.no_grad():
                        p_teacher = F.softmax(cos_teacher * inv_td, dim=-1)
                    rsd_terms = [
                        F.kl_div(F.log_softmax(cos_m * inv_td, dim=-1), p_teacher, reduction="batchmean")
                        for cos_m in prefix_cos_list
                    ]
                    loss_rsd = torch.stack(rsd_terms).mean()
                    loss_total = loss_nce_total + self.lambda_rsd * loss_rsd
                elif use_ausd_joint:
                    row_idx = torch.arange(B, device=q_f.device, dtype=torch.long)
                    num_neg = float(max(B * B - B, 1))
                    ausd_terms = []
                    for cos_m in prefix_cos_list:
                        diff = cos_m - cos_teacher
                        pos_sq_sum = diff[row_idx, pos_idx].square().sum()
                        neg_sq_sum = diff.square().sum() - pos_sq_sum
                        ausd_terms.append(0.5 * (pos_sq_sum / float(B) + neg_sq_sum / num_neg))
                    loss_ausd_joint = torch.stack(ausd_terms).mean()
                    loss_total = loss_nce_total + self.lambda_ausd * loss_ausd_joint

            logs["enc/nce_total"] = loss_nce_total.detach()
            logs["enc/rsd_loss"] = loss_rsd.detach()
            logs["enc/ausd_joint_loss"] = loss_ausd_joint.detach()
            logs["enc/loss_total"] = loss_total.detach()
        return loss_total, logs, U_leaf

    def step_basis(
        self,
        H_nce: Optional[torch.Tensor],
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        *,
        eta_u: float,
        pos_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        One Flag-Manifold Riemannian RMS-Momentum + Polar Retraction step on
        L_flag(U) = L_NCE(U) + lambda_ausd * L_AUSD(U).
        """
        dev = e_q.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        eta_tensor = torch.tensor(float(eta_u), device=dev, dtype=torch.float32)

        if not self.ausd_dims or eta_u <= 0.0 or e_q.size(0) < 2 or e_p.size(0) < 2:
            return {
                "flag/eta_u": eta_tensor,
                "flag/ausd_loss": zero,
                "flag/ausd_grad_ratio": zero,
                "flag/grad_norm_u": zero,
                "flag/u_delta": zero,
                "flag/u_from_eye": orthogonal_distance(self.U),
                "flag/u_from_init": orthogonal_distance(self.U, self.U_init),
            }

        B = e_q.size(0)
        if pos_idx is None:
            pos_idx = torch.arange(B, device=dev, dtype=torch.long)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            H_total = (
                H_nce.detach().to(device=dev, dtype=torch.float32).clone()
                if H_nce is not None
                else torch.zeros_like(self.U)
            )
            loss_ausd = zero
            ausd_grad_ratio = zero

            if self.reg_type == "ausd" and self.lambda_ausd > 0.0:
                with torch.no_grad():
                    q_hat = F.normalize(e_q.detach().float(), p=2, dim=-1, eps=self.eps)
                    p_hat = F.normalize(e_p.detach().float(), p=2, dim=-1, eps=self.eps)
                    nce_norm = H_total.norm(p="fro")
                m_max = self.ausd_dims[-1]
                with torch.enable_grad():
                    U_sub = self.U[:, :m_max].detach().clone().requires_grad_(True)
                    dist_terms = self._compute_ausd_terms(q_hat, p_hat, U_sub, pos_idx)
                    loss_ausd_t = torch.stack(dist_terms).mean()
                    (H_ausd_sub,) = torch.autograd.grad(loss_ausd_t, U_sub)
                H_ausd_scaled = self.lambda_ausd * H_ausd_sub.detach()
                H_total[:, :m_max] = H_total[:, :m_max] + H_ausd_scaled
                loss_ausd = loss_ausd_t.detach()
                ausd_grad_ratio = H_ausd_scaled.norm(p="fro") / (nce_norm + self.eps)

            with torch.no_grad():
                omega = self._project_flag_horizontal(H_total)
                omega_norm_sq = omega.square().sum()

                self._u_step_count += 1
                self.M_skew.mul_(self.beta1_u).add_(omega, alpha=1.0 - self.beta1_u)
                self.V_rms.mul_(self.beta2_u).add_(omega_norm_sq, alpha=1.0 - self.beta2_u)

                m_hat = self.M_skew / (1.0 - self.beta1_u ** self._u_step_count)
                v_hat = self.V_rms / (1.0 - self.beta2_u ** self._u_step_count)
                direction_skew = m_hat / (v_hat.sqrt() + self.eps)

                G = self.U @ direction_skew
                step_norm_sq = (eta_u * eta_u) * direction_skew.square().sum()
                U_new = polar_retraction(self.U - eta_u * G, method=self.retraction, step_norm_sq=step_norm_sq)

                valid = torch.isfinite(U_new).all()
                U_next = torch.where(valid, U_new, self.U)
                u_delta = (U_next - self.U).norm(p="fro")
                self.U.copy_(U_next)

                return {
                    "flag/eta_u": eta_tensor,
                    "flag/ausd_loss": loss_ausd,
                    "flag/ausd_grad_ratio": ausd_grad_ratio,
                    "flag/grad_norm_u": omega_norm_sq.sqrt(),
                    "flag/u_delta": u_delta,
                    "flag/u_from_eye": orthogonal_distance(self.U),
                    "flag/u_from_init": orthogonal_distance(self.U, self.U_init),
                }

    def project(self, embeddings: torch.Tensor, target_dim: Optional[int] = None) -> torch.Tensor:
        """Project and L2-normalize embeddings onto prefix target_dim (raw normalized at full_dim)."""
        if target_dim is None or target_dim == self.dim:
            return F.normalize(embeddings, p=2, dim=-1, eps=self.eps)
        if isinstance(target_dim, bool) or not isinstance(target_dim, int) or not 1 <= target_dim <= self.dim:
            raise ValueError(f"target_dim must be an integer in [1, {self.dim}].")
        V_k = self.U[:, :target_dim].detach().to(device=embeddings.device, dtype=embeddings.dtype)
        return F.normalize(embeddings @ V_k, p=2, dim=-1, eps=self.eps)
