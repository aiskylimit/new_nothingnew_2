"""FlagMRL-2: Hardness-Weighted Spherical Distortion (HSD) orthogonal basis manager."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _polar_retraction(Y: torch.Tensor) -> torch.Tensor:
    """Exact Polar Retraction Y (Y^T Y)^{-1/2} onto O(d) via eigh, with SVD fallback."""
    gram = Y.T @ Y
    gram = 0.5 * (gram + gram.T)
    eigvals, eigvecs = torch.linalg.eigh(gram)
    if torch.isfinite(eigvals).all() and float(eigvals[0].item()) > 1e-6:
        inv_sqrt = (eigvecs * eigvals.rsqrt()) @ eigvecs.T
        U_new = Y @ inv_sqrt
        if torch.isfinite(U_new).all():
            return U_new
    L, _, Vh = torch.linalg.svd(Y, full_matrices=False)
    return L @ Vh


def resolve_dims(full_dim: int, dims: Optional[List[int]] = None) -> List[int]:
    if isinstance(full_dim, bool) or not isinstance(full_dim, int) or full_dim < 1:
        raise ValueError("full_dim must be a positive integer.")
    if dims is None:
        resolved = [d for d in (16, 32, 64, 128, 256, 512) if d < full_dim] + [full_dim]
    else:
        resolved = list(dims)
    if not resolved or any(isinstance(d, bool) or not isinstance(d, int) or not 0 < d <= full_dim
                           for d in resolved):
        raise ValueError("Each dimension must be an integer in [1, full_dim].")
    return sorted(set(resolved + [full_dim]))


class FlagMRL2Basis(nn.Module):
    """
    Minimal single-GPU FlagMRL-2 orthogonal basis manager.
    - U is stored as a persistent float32 buffer (ignored by encoder optimizer, saved in state_dict).
    - Adds only ONE hyperparameter over standard MRL: constant `lr_u`.
    """

    def __init__(
        self,
        dim: int,
        m_dims: List[int],
        tau: float = 0.05,
        lr_u: float = 0.01,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        assert len(m_dims) >= 1 and sorted(set(m_dims)) == list(m_dims), "m_dims must be strictly ascending."
        assert m_dims[0] >= 1 and m_dims[-1] <= dim, f"m_dims ({m_dims}) must lie in [1, {dim}]."
        assert tau > 0.0, f"tau must be positive, got {tau}."
        assert lr_u >= 0.0, f"lr_u must be nonnegative, got {lr_u}."
        assert eps > 0.0, f"eps must be positive, got {eps}."

        self.dim = dim
        self.m_dims = list(m_dims)
        self.hsd_dims = [m for m in self.m_dims if m < dim]
        self.tau = tau
        self.lr_u = lr_u
        self.eps = eps

        # Initialize U = I_d so t=0 matches standard MRL exactly
        self.register_buffer("U", torch.eye(dim, dtype=torch.float32), persistent=True)

    def update_basis(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        lr_scale: float = 1.0,
        pos_idx: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        One step of Riemannian SGD + Polar Retraction on Alignment-Uniformity
        Log-Spherical Distortion (Log-AUSD) in float32.
        Uses detached embeddings; never touches encoder gradients.
        """
        eta_u = float(self.lr_u * lr_scale)
        if not self.hsd_dims or eta_u <= 0.0 or e_q.shape[0] < 2 or e_p.shape[0] < 2:
            return {"hsd/eta_u": eta_u}

        B = e_q.shape[0]
        N = e_p.shape[0]
        if pos_idx is None:
            pos_idx = torch.arange(B, device=e_q.device, dtype=torch.long)

        logs: Dict[str, float] = {"hsd/eta_u": eta_u}
        with torch.amp.autocast(device_type=e_q.device.type, enabled=False):
            with torch.enable_grad():
                q_hat = F.normalize(e_q.detach().float(), p=2, dim=-1, eps=self.eps)  # (B, d)
                p_hat = F.normalize(e_p.detach().float(), p=2, dim=-1, eps=self.eps)  # (N, d)

                with torch.no_grad():
                    S_full = q_hat @ p_hat.T  # (B, N)
                    row_idx = torch.arange(B, device=q_hat.device)
                    neg_mask = torch.ones((B, N), device=q_hat.device, dtype=torch.bool)
                    neg_mask[row_idx, pos_idx] = False

                U_var = self.U.detach().clone().requires_grad_(True)
                Y_q = q_hat @ U_var
                Y_p = p_hat @ U_var

                loss_sum = torch.zeros((), device=q_hat.device, dtype=torch.float32)
                dist_sum = 0.0
                for m_k in self.hsd_dims:
                    q_k = F.normalize(Y_q[:, :m_k], p=2, dim=-1, eps=self.eps)
                    p_k = F.normalize(Y_p[:, :m_k], p=2, dim=-1, eps=self.eps)
                    S_k = q_k @ p_k.T
                    diff_sq = (S_k - S_full).pow(2)
                    align_k = 0.5 * diff_sq[row_idx, pos_idx].mean()
                    unif_k = 0.5 * diff_sq[neg_mask].mean()
                    dist_k = align_k + unif_k
                    loss_sum = loss_sum + torch.log(dist_k + self.eps)
                    dist_val = float(dist_k.detach().item())
                    dist_sum += dist_val
                    logs[f"hsd/loss_dim_{m_k}"] = dist_val

                loss_flag = loss_sum / float(len(self.hsd_dims))
                (H,) = torch.autograd.grad(loss_flag, U_var)

            with torch.no_grad():
                if not torch.isfinite(H).all():
                    logs["hsd/skipped_nonfinite"] = 1.0
                    return logs

                # Tangent space projection on O(d)
                ut_h = self.U.T @ H
                G = H - self.U @ (0.5 * (ut_h + ut_h.T))

                # Polar retraction onto O(d): Y (Y^T Y)^{-1/2} == L R^T
                Y = self.U - eta_u * G
                U_new = _polar_retraction(Y)

                eye = torch.eye(self.dim, device=self.U.device, dtype=self.U.dtype)
                logs["hsd/loss_total"] = float(loss_flag.item())
                logs["hsd/dist_total"] = dist_sum / float(len(self.hsd_dims))
                logs["hsd/grad_norm_u"] = float(G.norm(p="fro").item())
                logs["hsd/u_delta"] = float((U_new - self.U).norm(p="fro").item())
                logs["hsd/u_from_eye"] = float((U_new - eye).norm(p="fro").item())
                self.U.copy_(U_new)

        return logs

    def compute_encoder_loss(
        self,
        e_q: torch.Tensor,
        e_p: torch.Tensor,
        pos_idx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Standard multilevel InfoNCE loss w.r.t. encoder embeddings using current U as constant.
        Matches baseline MRL/loss.py: sum of one-way InfoNCE across m_dims in FP32.
        """
        B = e_q.shape[0]
        if pos_idx is None:
            pos_idx = torch.arange(B, device=e_q.device, dtype=torch.long)

        with torch.amp.autocast(device_type=e_q.device.type, enabled=False):
            q_f = e_q.float()
            p_f = e_p.float()
            U_const = self.U.detach().to(device=q_f.device, dtype=torch.float32)
            z_q = q_f @ U_const
            z_p = p_f @ U_const

            loss_total = torch.zeros((), device=q_f.device, dtype=torch.float32)
            logs: Dict[str, float] = {}
            for m_k in self.m_dims:
                q_k = F.normalize(z_q[:, :m_k], p=2, dim=-1, eps=self.eps)
                p_k = F.normalize(z_p[:, :m_k], p=2, dim=-1, eps=self.eps)
                logits = (q_k @ p_k.T) / self.tau
                loss_k = F.cross_entropy(logits, pos_idx)
                loss_total = loss_total + loss_k
                logs[f"enc/nce_dim_{m_k}"] = float(loss_k.detach().item())

            logs["enc/loss_total"] = float(loss_total.detach().item())
        return loss_total, logs

    def project(self, embeddings: torch.Tensor, target_dim: Optional[int] = None) -> torch.Tensor:
        """Inference projection for evaluation on any supported dimension."""
        if target_dim is None or target_dim == self.dim:
            return F.normalize(embeddings, p=2, dim=-1, eps=self.eps)
        V_k = self.U[:, :target_dim].detach().to(device=embeddings.device, dtype=embeddings.dtype)
        return F.normalize(embeddings @ V_k, p=2, dim=-1, eps=self.eps)
