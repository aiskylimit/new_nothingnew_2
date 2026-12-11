"""Riemannian Flag-Manifold orthogonal basis manager for FlagMRL-3.

Maintains an exact orthonormal basis U in O(d) as a persistent FP32 buffer (0 extra
optimizer parameters) representing a point [U] on the Flag Manifold
Fl(m_1, ..., m_{K-1}; d) = O(d) / (O(m_1) x O(m_2 - m_1) x ... x O(d - m_{K-1})).

Joint objective over encoder parameters theta and Flag basis U:
    L(theta, U) = sum_{k=1}^K L_NCE^(m_k)(theta, U) + lambda_reg * L_reg(theta, U)
where L_reg is either:
  - `rsd` (default): Cross-Dimensional Relational Self-Distillation (KL from stop_grad(S_full)
    to each truncated prefix S_{m_k} with softmax temperature `rsd_temp`),
  - `rsd_scaled`: Temperature-normalized RSD: (tau_d / tau)^2 * KL(P_full(tau_d) || P_k(tau_d)),
    decoupling softness tau_d from gradient magnitude so lambda_rsd stays fixed (e.g. 1.0),
  - `rsd_jsd`: Full-row Jensen-Shannon Divergence variant of RSD (bounded, symmetric),
  - `cka`: Centered Kernel Alignment (1 - Linear CKA on cross-similarity & query Gram matrices,
    zero temperature hyperparameter),
  - `nrsd`: Decoupled Non-Target Relational Self-Distillation (off-diagonal KL over j != pos_i
    from stop_grad(S_full) to each truncated prefix S_{m_k}),
  - `nrsd_gram`: NRSD on query-positive similarities plus intra-batch query self-similarity
    Gram matrix distillation (off-diagonal KL over j != i on G_qq), or
  - `ausd`: Joint Alignment-Uniformity Spherical Distortion (MSE between S_{m_k} and
    stop_grad(S_full), balanced equally over positive and negative pairs).

Basis U is initialized as Haar-uniform orthogonal (`random`, default) or `identity`,
and updated via exact Flag-Manifold horizontal tangent projection, body-frame Riemannian
RMS-Momentum in so(d), and 4-step IEEE-FP32 Newton-Schulz Polar Retraction.
"""

from contextlib import contextmanager
import math
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

BASE_MATRYOSHKA_DIMS: Tuple[int, ...] = (16, 32, 64, 128, 256, 512)
VALID_U_INITS = ("random", "cayley", "identity")
VALID_U_SCHEDULERS = ("constant", "cosine", "coupled")
VALID_U_OPTIMIZERS = ("rms_momentum", "sgd")
VALID_RETRACTIONS = ("newton_schulz", "eigh")
VALID_REG_TYPES = ("rsd", "rsd_scaled", "rsd_jsd", "cka", "nrsd", "nrsd_gram", "ausd")


@contextmanager
def _ieee_fp32_matmul() -> Iterator[None]:
    """Disable TF32 rounding during FP32 orthogonalization GEMMs."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def resolve_dims(hidden_dim: int, matryoshka_dims: Optional[List[int]] = None) -> List[int]:
    if isinstance(hidden_dim, bool) or not isinstance(hidden_dim, int) or hidden_dim < 1:
        raise ValueError("hidden_dim must be a positive integer.")
    dims = (
        [d for d in BASE_MATRYOSHKA_DIMS if d < hidden_dim] + [hidden_dim]
        if matryoshka_dims is None
        else list(matryoshka_dims)
    )
    if not dims or any(isinstance(d, bool) or not isinstance(d, int) or not 1 <= d <= hidden_dim for d in dims):
        raise ValueError(f"matryoshka_dims must contain integers in [1, {hidden_dim}].")
    return sorted(set(dims))


@torch.no_grad()
def orthogonality_error(U: torch.Tensor) -> float:
    """Compute ||U^T U - I||_F in IEEE FP32."""
    with _ieee_fp32_matmul(), torch.amp.autocast(device_type=U.device.type, enabled=False):
        U_f = U.detach().float()
        eye = torch.eye(U_f.size(1), device=U_f.device, dtype=torch.float32)
        return float(torch.linalg.matrix_norm(U_f.T @ U_f - eye, ord="fro").item())


@torch.no_grad()
def orthogonal_distance(U: torch.Tensor, reference: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Exact Frobenius distance ||U - R||_F in FP32 (defaults to R = I_d)."""
    U_f = U.detach().float()
    if reference is None:
        diag = torch.diagonal(U_f)
        off_sq = U_f.square().sum() - diag.square().sum()
        return (off_sq + (diag - 1.0).square().sum()).clamp_min(0.0).sqrt()
    return torch.linalg.matrix_norm(U_f - reference.detach().to(device=U_f.device, dtype=torch.float32), ord="fro")


@torch.no_grad()
def polar_retraction(
    M: torch.Tensor,
    *,
    method: str = "newton_schulz",
    step_norm_sq: Optional[torch.Tensor] = None,
    num_iters: int = 4,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Project M = U - eta * G back onto O(d) via Polar Retraction in IEEE FP32."""
    with _ieee_fp32_matmul(), torch.amp.autocast(device_type=M.device.type, enabled=False):
        X = M.float()
        if method == "eigh":
            gram = X.T @ X
            gram = 0.5 * (gram + gram.T)
            eigvals, eigvecs = torch.linalg.eigh(gram)
            inv_sqrt = eigvals.clamp_min(eps).rsqrt()
            return X @ ((eigvecs * inv_sqrt.unsqueeze(0)) @ eigvecs.T)

        if method != "newton_schulz":
            raise ValueError(f"Unsupported retraction '{method}'; expected one of {VALID_RETRACTIONS}.")

        if step_norm_sq is not None:
            X = X * (1.0 + step_norm_sq.float()).rsqrt()
        else:
            X = X / (X.norm(p="fro") / math.sqrt(float(X.size(0)))).clamp_min(1.0)

        for _ in range(num_iters):
            A = X.T @ X
            X = X @ (1.5 * torch.eye(X.size(1), device=X.device, dtype=torch.float32) - 0.5 * A)
        return X


def compute_u_lr(
    lr_u: float,
    step_idx: int,
    total_steps: int,
    scheduler_type: str = "constant",
    encoder_lr_scale: float = 1.0,
) -> float:
    """Learning rate schedule for Flag basis U."""
    if lr_u <= 0.0:
        return 0.0
    if scheduler_type == "constant":
        return float(lr_u)
    if scheduler_type == "coupled":
        return float(lr_u * encoder_lr_scale)
    if scheduler_type != "cosine":
        raise ValueError(f"Unsupported u_scheduler '{scheduler_type}'; expected one of {VALID_U_SCHEDULERS}.")
    progress = min(max(float(step_idx) / float(max(total_steps, 1)), 0.0), 1.0)
    return float(0.5 * lr_u * (1.0 + math.cos(math.pi * progress)))


def _sample_haar_orthogonal(dim: int, seed: int) -> torch.Tensor:
    """Sample a Haar-uniform random orthogonal matrix in O(d) via sign-corrected QR."""
    gen = torch.Generator().manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(dim, dim, generator=gen, dtype=torch.float32))
    signs = torch.diag(R).sign()
    signs[signs == 0] = 1.0
    return (Q * signs.unsqueeze(0)).contiguous()


def _sample_cayley_orthogonal(dim: int, seed: int) -> torch.Tensor:
    """
    Sample a rotationally invariant orthogonal matrix in SO(d) via the Cayley map
    from the Lie algebra so(d):
        A = (W - W^T) / sqrt(2d) in so(d),   U_0 = (I + A)^{-1} (I - A) in SO(d).
    """
    gen = torch.Generator().manual_seed(seed)
    W = torch.randn(dim, dim, generator=gen, dtype=torch.float64)
    A = (W - W.T) / math.sqrt(2.0 * float(dim))
    eye = torch.eye(dim, dtype=torch.float64)
    U = torch.linalg.solve(eye + A, eye - A)
    return U.to(dtype=torch.float32).contiguous()


def _off_diagonal_kl(
    prefix_mats: List[torch.Tensor],
    teacher_mat: torch.Tensor,
    inv_td: float,
    off_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean row-wise KL divergence over masked off-diagonal (B, B-1) entries (NaN-free)."""
    B = teacher_mat.size(0)
    with torch.no_grad():
        teacher_off = teacher_mat[off_mask].view(B, B - 1)
        p_teacher_off = F.softmax(teacher_off * inv_td, dim=-1)
    kl_terms = [
        F.kl_div(
            F.log_softmax(mat[off_mask].view(B, B - 1) * inv_td, dim=-1),
            p_teacher_off,
            reduction="batchmean",
        )
        for mat in prefix_mats
    ]
    return torch.stack(kl_terms).mean()


def _double_center(mat: torch.Tensor) -> torch.Tensor:
    """Double-center a square matrix: H M H where H = I - (1/B) 1 1^T."""
    return mat - mat.mean(dim=-1, keepdim=True) - mat.mean(dim=-2, keepdim=True) + mat.mean()


def _centered_cka_loss(
    prefix_mats: List[torch.Tensor],
    teacher_mat: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Mean (1 - Linear CKA) between truncated prefix matrices and detached full-dim teacher."""
    with torch.no_grad():
        t_c = _double_center(teacher_mat)
        t_norm = t_c.square().sum().clamp_min(eps * eps).sqrt()
    losses = []
    for mat in prefix_mats:
        s_c = _double_center(mat)
        s_norm = s_c.square().sum().clamp_min(eps * eps).sqrt()
        cka = (s_c * t_c).sum() / (s_norm * t_norm)
        losses.append(1.0 - cka)
    return torch.stack(losses).mean()


class FlagMRL3Basis(nn.Module):
    """
    Orthogonal Flag basis U in O(d) updated via Flag-Manifold Riemannian RMS-Momentum
    on the joint Multilevel InfoNCE + RSD / AUSD objective.
    """

    def __init__(
        self,
        dim: int,
        m_dims: List[int],
        tau: float = 0.05,
        lr_u: float = 0.05,
        u_optimizer: str = "rms_momentum",
        reg_type: str = "rsd",
        lambda_rsd: float = 4.0,
        rsd_temp: float = 0.1,
        lambda_ausd: float = 0.0,
        lambda_energy: float = 0.0,
        beta1_u: float = 0.9,
        beta2_u: float = 0.999,
        eps: float = 1e-8,
        u_init: str = "random",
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
        if u_optimizer not in VALID_U_OPTIMIZERS:
            raise ValueError(f"u_optimizer must be one of {VALID_U_OPTIMIZERS}, got '{u_optimizer}'.")
        if reg_type not in VALID_REG_TYPES:
            raise ValueError(f"reg_type must be one of {VALID_REG_TYPES}, got '{reg_type}'.")
        if not math.isfinite(lambda_rsd) or lambda_rsd < 0.0:
            raise ValueError(f"lambda_rsd must be nonnegative and finite, got {lambda_rsd}.")
        if not math.isfinite(rsd_temp) or rsd_temp <= 0.0:
            raise ValueError(f"rsd_temp must be positive and finite, got {rsd_temp}.")
        if not math.isfinite(lambda_ausd) or lambda_ausd < 0.0:
            raise ValueError(f"lambda_ausd must be nonnegative and finite, got {lambda_ausd}.")
        if not math.isfinite(lambda_energy) or lambda_energy < 0.0:
            raise ValueError(f"lambda_energy must be nonnegative and finite, got {lambda_energy}.")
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
        self.prefix_dims = [m for m in self.m_dims if m < dim]
        self.tau = float(tau)
        self.lr_u = float(lr_u)
        self.u_optimizer = u_optimizer
        self.reg_type = reg_type
        self.lambda_rsd = float(lambda_rsd)
        self.rsd_temp = float(rsd_temp)
        self.lambda_ausd = float(lambda_ausd)
        self.lambda_energy = float(lambda_energy)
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
        elif u_init == "cayley":
            init_u = _sample_cayley_orthogonal(dim, seed)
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
        Canonical horizontal Riemannian gradient Omega = pi_Fl(skew(U^T H)) in so(d)
        for the Flag Manifold Fl(m_1, ..., m_{K-1}; d).
        Zeroing intra-block diagonal blocks removes gauge-redundant rotations within each block.
        """
        ut_h = self.U.T @ H
        omega = 0.5 * (ut_h - ut_h.T)
        for s_beg, s_end in self._flag_blocks:
            omega[s_beg:s_end, s_beg:s_end] = 0.0
        return omega

    def compute_encoder_loss(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        pos_idx: Optional[torch.Tensor] = None,
        *,
        require_u_grad: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Optional[torch.Tensor]]:
        """
        Block-incremental multilevel InfoNCE + optional RSD or AUSD regularizer.
        When `require_u_grad=True`, projects through a leaf clone `U_leaf` with requires_grad=True
        so the single encoder `.backward()` simultaneously computes dL/dU for free.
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

            use_rsd = self.reg_type == "rsd" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_rsd_scaled = self.reg_type == "rsd_scaled" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_rsd_jsd = self.reg_type == "rsd_jsd" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_cka = self.reg_type == "cka" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_nrsd = self.reg_type == "nrsd" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_nrsd_gram = self.reg_type == "nrsd_gram" and self.lambda_rsd > 0.0 and len(self.prefix_dims) > 0
            use_ausd = self.reg_type == "ausd" and self.lambda_ausd > 0.0 and len(self.prefix_dims) > 0
            use_energy = self.lambda_energy > 0.0 and len(self.prefix_dims) > 0
            collect_cos = use_rsd or use_rsd_scaled or use_rsd_jsd or use_cka or use_nrsd or use_nrsd_gram or use_ausd
            collect_qq = use_nrsd_gram or use_cka
            prefix_cos_list: List[torch.Tensor] = []
            cos_full: Optional[torch.Tensor] = None
            prefix_qq_list: List[torch.Tensor] = []
            cos_qq_full: Optional[torch.Tensor] = None

            prev = 0
            dot = nq_sq = np_sq = dot_qq = None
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
                loss_k = F.cross_entropy(cos_k * inv_tau, pos_idx)
                loss_nce_total = loss_nce_total + loss_k
                logs[f"enc/nce_dim_{m_k}"] = loss_k.detach()
                if collect_cos:
                    if m_k < self.dim:
                        prefix_cos_list.append(cos_k)
                    else:
                        cos_full = cos_k
                if collect_qq:
                    blk_dot_qq = zq_blk @ zq_blk.T
                    dot_qq = blk_dot_qq if prev == 0 else dot_qq + blk_dot_qq
                    cos_qq_k = dot_qq * (inv_rq @ inv_rq.T)
                    if m_k < self.dim:
                        prefix_qq_list.append(cos_qq_k)
                    else:
                        cos_qq_full = cos_qq_k
                prev = m_k

            loss_reg = torch.zeros((), device=q_f.device, dtype=torch.float32)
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
                    reg_terms = [
                        F.kl_div(F.log_softmax(cos_m * inv_td, dim=-1), p_teacher, reduction="batchmean")
                        for cos_m in prefix_cos_list
                    ]
                    loss_reg = torch.stack(reg_terms).mean()
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                elif use_rsd_scaled:
                    inv_td = 1.0 / self.rsd_temp
                    temp_scale = (self.rsd_temp / self.tau) ** 2
                    with torch.no_grad():
                        p_teacher = F.softmax(cos_teacher * inv_td, dim=-1)
                    reg_terms = [
                        F.kl_div(F.log_softmax(cos_m * inv_td, dim=-1), p_teacher, reduction="batchmean")
                        for cos_m in prefix_cos_list
                    ]
                    loss_reg = temp_scale * torch.stack(reg_terms).mean()
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                elif use_rsd_jsd:
                    inv_td = 1.0 / self.rsd_temp
                    with torch.no_grad():
                        log_p_teacher = F.log_softmax(cos_teacher * inv_td, dim=-1)
                        p_teacher = log_p_teacher.exp()
                    reg_terms = []
                    for cos_m in prefix_cos_list:
                        log_p_student = F.log_softmax(cos_m * inv_td, dim=-1)
                        p_student = log_p_student.exp()
                        log_m = (0.5 * (p_teacher + p_student)).clamp_min(1e-12).log()
                        jsd_m = 0.5 * (
                            p_teacher * (log_p_teacher - log_m)
                            + p_student * (log_p_student - log_m)
                        ).sum(dim=-1).mean()
                        reg_terms.append(jsd_m)
                    loss_reg = torch.stack(reg_terms).mean()
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                elif use_cka:
                    loss_cka_qp = _centered_cka_loss(prefix_cos_list, cos_teacher, eps=self.eps)
                    if cos_qq_full is None:
                        with torch.no_grad():
                            q_hat_full = F.normalize(q_f.detach(), p=2, dim=-1, eps=self.eps)
                            cos_qq_full = q_hat_full @ q_hat_full.T
                    loss_cka_qq = _centered_cka_loss(prefix_qq_list, cos_qq_full.detach(), eps=self.eps)
                    loss_reg = 0.5 * (loss_cka_qp + loss_cka_qq)
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                    logs["enc/cka_qp"] = loss_cka_qp.detach()
                    logs["enc/cka_qq"] = loss_cka_qq.detach()
                elif use_nrsd:
                    inv_td = 1.0 / self.rsd_temp
                    off_mask = torch.ones((B, B), device=q_f.device, dtype=torch.bool)
                    off_mask.scatter_(1, pos_idx.unsqueeze(1), False)
                    loss_reg = _off_diagonal_kl(prefix_cos_list, cos_teacher, inv_td, off_mask)
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                elif use_nrsd_gram:
                    inv_td = 1.0 / self.rsd_temp
                    qp_off_mask = torch.ones((B, B), device=q_f.device, dtype=torch.bool)
                    qp_off_mask.scatter_(1, pos_idx.unsqueeze(1), False)
                    loss_nrsd_qp = _off_diagonal_kl(prefix_cos_list, cos_teacher, inv_td, qp_off_mask)

                    if cos_qq_full is None:
                        with torch.no_grad():
                            q_hat_full = F.normalize(q_f.detach(), p=2, dim=-1, eps=self.eps)
                            cos_qq_full = q_hat_full @ q_hat_full.T
                    qq_off_mask = ~torch.eye(B, device=q_f.device, dtype=torch.bool)
                    loss_nrsd_qq = _off_diagonal_kl(prefix_qq_list, cos_qq_full.detach(), inv_td, qq_off_mask)

                    loss_reg = 0.5 * (loss_nrsd_qp + loss_nrsd_qq)
                    loss_total = loss_nce_total + self.lambda_rsd * loss_reg
                    logs["enc/nrsd_qp"] = loss_nrsd_qp.detach()
                    logs["enc/nrsd_qq"] = loss_nrsd_qq.detach()
                elif use_ausd:
                    row_idx = torch.arange(B, device=q_f.device, dtype=torch.long)
                    num_neg = float(max(B * B - B, 1))
                    reg_terms = []
                    for cos_m in prefix_cos_list:
                        diff = cos_m - cos_teacher
                        pos_sq_sum = diff[row_idx, pos_idx].square().sum()
                        neg_sq_sum = diff.square().sum() - pos_sq_sum
                        reg_terms.append(0.5 * (pos_sq_sum / float(B) + neg_sq_sum / num_neg))
                    loss_reg = torch.stack(reg_terms).mean()
                    loss_total = loss_nce_total + self.lambda_ausd * loss_reg

            if use_energy and U_leaf is not None:
                # Flag-PCA / Brockett energy functional: stop-grad on embeddings prevents encoder
                # dimensionality collapse while rotating U toward high-variance semantic directions.
                q_hat_sg = F.normalize(q_f.detach(), p=2, dim=-1, eps=self.eps)
                p_hat_sg = F.normalize(p_f.detach(), p=2, dim=-1, eps=self.eps)
                zq_sg = q_hat_sg @ U_leaf
                zp_sg = p_hat_sg @ U_leaf
                e_sq = 0.5 * (zq_sg.square().mean(dim=0) + zp_sg.square().mean(dim=0))
                cum_energy = torch.cumsum(e_sq, dim=0)
                prefix_idx = torch.tensor([m - 1 for m in self.prefix_dims], device=q_f.device, dtype=torch.long)
                prefix_energy = cum_energy[prefix_idx].mean()
                loss_total = loss_total - self.lambda_energy * prefix_energy
                logs["enc/prefix_energy"] = prefix_energy.detach()

            logs["enc/nce_total"] = loss_nce_total.detach()
            logs["enc/reg_loss"] = loss_reg.detach()
            logs["enc/loss_total"] = loss_total.detach()
        return loss_total, logs, U_leaf

    @torch.no_grad()
    def step_basis(self, H_u: Optional[torch.Tensor], *, eta_u: float) -> Dict[str, torch.Tensor]:
        """One Flag-Manifold Riemannian RMS-Momentum + Polar Retraction step on U."""
        dev = self.U.device
        zero = torch.zeros((), device=dev, dtype=torch.float32)
        eta_tensor = torch.tensor(float(eta_u), device=dev, dtype=torch.float32)

        if not self.prefix_dims or eta_u <= 0.0 or H_u is None:
            return {
                "flag/eta_u": eta_tensor,
                "flag/grad_norm_u": zero,
                "flag/u_delta": zero,
                "flag/u_from_eye": orthogonal_distance(self.U),
                "flag/u_from_init": orthogonal_distance(self.U, self.U_init),
            }

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            H = H_u.detach().to(device=dev, dtype=torch.float32)
            omega = self._project_flag_horizontal(H)
            omega_norm_sq = omega.square().sum()

            self._u_step_count += 1
            if self.u_optimizer == "sgd":
                direction_skew = omega
            else:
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
