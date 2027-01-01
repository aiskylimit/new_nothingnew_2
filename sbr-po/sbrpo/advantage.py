"""SBR-PO advantage (SBR-PO_v2, Eq. 6) and the GRPO advantage it replaces.

All functions take rewards of shape [G, K]: G prompts, K responses per prompt.
"""

import math

import torch


def sbr_advantage(r, delta, gamma=2.0, tau=0.1, h="lr", prompt_weight=True):
    """delta[g, i] = log pi_theta(y_i|x) - log pi_ref(y_i|x), summed over response tokens.

    prompt_weight=True divides each prompt by Z (more weight on hard prompts, as in MaxRL). False gives every
    prompt the same weight: for 0/1 rewards the first step is then exactly r - mean(r).
    """
    r, delta = r.double(), delta.double()
    zs = gamma * (r[:, :, None] - r[:, None, :])  # target log-ratio z*
    z = gamma * tau * (delta[:, :, None] - delta[:, None, :])  # current log-ratio z
    z = z.clamp(-50, 50)  # avoids inf - inf in sba and kliep; lr is flat there
    if h == "lr":
        f = 2 * torch.cosh(zs / 2) ** 2 * (torch.tanh(zs / 2) - torch.tanh(z / 2))
    elif h == "sba":  # lambda = -1/2
        f = 2 * torch.cosh(zs / 2) * torch.sinh((zs - z) / 2)
    elif h == "kliep":
        f = torch.sinh(zs) - torch.sinh(z)
    else:
        raise ValueError(f"unknown generator {h!r}")
    r_min = r.min(dim=1, keepdim=True).values
    if prompt_weight:
        Z = torch.exp(gamma * (r - r_min)).mean(dim=1, keepdim=True)
        scale = Z * (1 + math.exp(-gamma)) / 2
    else:
        scale = math.sinh(gamma)
    # Proposition 4: with the prompt weight, lr never exceeds 2K, so this changes nothing for it. sba and kliep
    # grow exponentially with drift (1e5 at 10 nats) and would end the training with nan.
    adv = (f.mean(dim=2) / scale).clamp(-2 * r.size(1), 2 * r.size(1))
    # Groups in which all rewards are equal carry no signal and are skipped.
    has_signal = r.max(dim=1, keepdim=True).values > r_min
    return (adv * has_signal).float()


def grpo_advantage(r):
    """Same as TRL's GRPOTrainer with scale_rewards=True."""
    return (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)
