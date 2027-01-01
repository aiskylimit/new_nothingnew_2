"""SBR-PO trainer: the official INTUITOR trainer with a different advantage.

Sampling, KL penalty to the initial model, log-probs and data flow are inherited unchanged. The
official GRPO and INTUITOR trainers share that code too, so the rows of Table 1 differ only in the
reward and in the advantage.
"""

import json
import os
from dataclasses import dataclass, field
from functools import wraps

import torch
from accelerate.utils import gather
from transformers import TrainerCallback
from trl import GRPOConfig

from .advantage import grpo_advantage, sbr_advantage
from .intuitor_trainer import INTUITORTrainer

# Self-certainty is divided by one scale per batch, shared by all its prompts (128 on MATH), so that the
# average within-group std is 0.5. That is the std of a balanced 0/1 reward, so gamma and tau keep the
# same meaning. A scale per group would bring back GRPO's own prompt weighting.
_TARGET_STD = 0.5


@dataclass
class SBRPOConfig(GRPOConfig):
    sbr_advantage: str = field(default="sbr", metadata={"help": "'sbr' or 'grpo'", "choices": ["sbr", "grpo"]})
    sbr_reward: str = field(
        default="accuracy",
        metadata={"help": "Reward used for training", "choices": ["accuracy", "self_certainty"]},
    )
    sbr_generator: str = field(default="lr", metadata={"help": "Generator h", "choices": ["lr", "sba", "kliep"]})
    sbr_gamma: float = field(default=2.0, metadata={"help": "Prompt weighting and shape of h"})
    sbr_tau: float = field(default=0.1, metadata={"help": "Trust region w.r.t. the rollout policy"})
    # The defaults of the next two are the setting of Table 1.
    sbr_prompt_weight: bool = field(default=True, metadata={"help": "Divide each prompt by Z (MaxRL-like weight)"})
    sbr_zero_truncated: bool = field(
        default=False, metadata={"help": "Reward 0 for responses cut at max_completion_length, also if correct"}
    )


class StopOnCollapse(TrainerCallback):
    """Ends a run whose accuracy has collapsed, instead of spending the remaining GPU hours on it."""

    window = 5  # rollouts (640 prompts)

    def on_log(self, args, state, control, **kwargs):
        acc = [log[k] for log in state.log_history if (k := "rewards/accuracy_reward/mean") in log]
        n = self.window
        if len(acc) < 2 * n:
            return
        means = [sum(acc[i : i + n]) / n for i in range(len(acc) - n + 1)]
        if means[-1] < 0.5 * max(means):
            raise RuntimeError(
                f"Collapse at step {state.global_step}: accuracy of the last {n} rollouts is {means[-1]:.3f}, "
                f"it was {max(means):.3f}. Use NUM_ITERATIONS=1 or a larger TAU."
            )


class MetricsFile(TrainerCallback):
    """Appends every log line to metrics.jsonl, so that the progress can be read during the run."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


class SBRPOTrainer(INTUITORTrainer):
    def __init__(self, *args, reward_funcs=None, **kwargs):
        reward_funcs = [self._recorded(f) for f in (reward_funcs or [])]
        super().__init__(*args, reward_funcs=reward_funcs, **kwargs)
        if self.loss_type != "bnpo" or self.use_liger_loss:
            raise ValueError("SBR-PO keeps the normalisation of the Table 1 baselines: use loss_type=bnpo, no liger loss.")
        if self.args.sbr_reward == "accuracy" and self.reward_func_names != ["accuracy_reward"]:
            raise ValueError("sbr_reward=accuracy needs reward_funcs: [accuracy].")
        if self.args.sbr_zero_truncated and self.args.sbr_reward != "accuracy":
            raise ValueError("sbr_zero_truncated is only implemented for sbr_reward=accuracy.")
        self.add_callback(MetricsFile())
        self.add_callback(StopOnCollapse())

    # ---- values computed inside the parent's _generate_and_score_completions that we reuse ----

    def _recorded(self, reward_func):
        @wraps(reward_func)
        def wrapper(*args, **kwargs):
            self._last_reward = reward_func(*args, **kwargs)
            return self._last_reward

        return wrapper

    def _get_per_token_self_certainty(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        if self.args.sbr_reward == "self_certainty":
            return super()._get_per_token_self_certainty(model, input_ids, attention_mask, logits_to_keep, batch_size)
        return torch.zeros(input_ids.size(0), logits_to_keep, device=input_ids.device)  # not needed: skip the forward

    def _get_advantage_from_sce(self, SCe, completion_mask):
        self._last_self_certainty = super()._get_advantage_from_sce(SCe, completion_mask)
        return self._last_self_certainty

    # ---- rewards ----

    def _group_rewards(self, batch):
        """Training rewards of all processes, shape [G, K]."""
        K, device = self.num_generations, self.accelerator.device
        if self.args.sbr_reward == "accuracy":
            # None = the gold answer could not be parsed. The whole group is then 0 and is skipped.
            local = torch.tensor([r or 0.0 for r in self._last_reward], device=device)
            if self.args.sbr_zero_truncated:
                # Same definition of "truncated" as completions/clipped_ratio in the parent: no EOS token.
                finished = (batch["completion_ids"] == self.processing_class.eos_token_id).any(dim=1)
                log = self._metrics["train" if self.model.training else "eval"]
                log["sbr/correct_but_truncated"].append(gather(local * ~finished).mean().item())
                local = local * finished
        else:
            local = self._last_self_certainty.float()
        rewards = gather(local).view(-1, K)

        if self.args.sbr_reward == "self_certainty" and self.args.sbr_advantage == "sbr":
            rewards = rewards * (_TARGET_STD / rewards.std(dim=1).mean().clamp(min=1e-3))
        return rewards

    # ---- advantages ----

    def _local_advantages(self, delta):
        """delta: [local batch]. Returns this process's slice of the advantages."""
        args, r = self.args, self._rewards
        delta = gather(delta).view_as(r)
        if not (delta.isfinite().all() and r.isfinite().all()):
            raise RuntimeError("nan or inf in the log-probabilities or rewards: the model is broken, stopping.")
        if args.sbr_advantage == "grpo":
            adv = grpo_advantage(r)
        else:
            adv = sbr_advantage(
                r, delta, args.sbr_gamma, args.sbr_tau, args.sbr_generator, args.sbr_prompt_weight
            )
        log = self._metrics["train" if self.model.training else "eval"]
        log["sbr/reward"].append(r.mean().item())
        log["sbr/delta_std"].append(delta.std(dim=1).mean().item())
        log["sbr/adv_absmax"].append(adv.abs().max().item())
        log["sbr/equal_reward_groups"].append((r.max(dim=1).values == r.min(dim=1).values).float().mean().item())
        n = adv.numel() // self.accelerator.num_processes
        return adv.flatten()[self.accelerator.process_index * n :][:n]

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        self._rewards = self._group_rewards(batch)
        # The model has not moved since the rollouts, so delta = 0.
        batch["advantages"] = self._local_advantages(torch.zeros(len(inputs), device=self.accelerator.device))
        if self.accelerator.is_main_process:
            self._save_samples(batch)
        return batch

    def _save_samples(self, batch, n=2):
        """The first two responses of every rollout, to read what the model writes."""
        row = {"step": self.state.global_step, "prompt": self._decode(batch["prompt_ids"][:1])[0]}
        row["responses"] = self._decode(batch["completion_ids"][:n])
        row["reward"] = self._rewards.flatten()[:n].tolist()
        with open(os.path.join(self.args.output_dir, "samples.jsonl"), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _decode(self, ids):
        return self.processing_class.batch_decode(ids, skip_special_tokens=True)

    def _prepare_inputs(self, accumulated_local_batch):
        accum = self.args.gradient_accumulation_steps
        if (
            self.args.sbr_advantage == "sbr"
            and self.model.training
            and self._buffered_inputs is not None
            and self._step % accum == 0  # a new optimizer step starts ...
            and self._step % (accum * self.num_iterations) != 0  # ... on rollouts that were already used
        ):
            self._refresh_advantages()
        return super()._prepare_inputs(accumulated_local_batch)

    @torch.no_grad()
    def _refresh_advantages(self):
        """Algorithm 1, line 3-4: recompute delta and the advantages at the current theta."""
        deltas = []
        for b in self._buffered_inputs:
            input_ids = torch.cat([b["prompt_ids"], b["completion_ids"]], dim=1)
            attention_mask = torch.cat([b["prompt_mask"], b["completion_mask"]], dim=1)
            logps = self._get_per_token_logps(self.model, input_ids, attention_mask, b["completion_ids"].size(1))
            deltas.append(((logps.float() - b["old_per_token_logps"].float()) * b["completion_mask"]).sum(dim=1))
        advantages = self._local_advantages(torch.cat(deltas))
        for b, adv in zip(self._buffered_inputs, advantages.chunk(len(self._buffered_inputs))):
            b["advantages"] = adv

    # ---- loss ----

    def _compute_loss(self, model, inputs):
        if self.args.sbr_advantage == "grpo":
            return super()._compute_loss(model, inputs)
        # Algorithm 1, line 5: no importance ratio and no clipping. With num_iterations=1 the gradient is
        # the same function of the advantages as in the parent, whose ratio is then exactly 1.
        mask = inputs["completion_mask"]
        input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], mask], dim=1)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, mask.size(1))
        loss = -inputs["advantages"].unsqueeze(1) * logps
        n_tokens = mask.sum().clamp(min=1.0)
        if self.beta != 0.0:  # KL penalty to the initial model, shared by every row of Table 1
            log_ratio = inputs["ref_per_token_logps"] - logps
            kl = torch.exp(log_ratio) - log_ratio - 1
            loss = loss + self.beta * kl
            mean_kl = self.accelerator.gather_for_metrics((kl * mask).sum() / n_tokens)
            self._metrics["train" if self.model.training else "eval"]["kl"].append(mean_kl.nanmean().item())
        loss = (loss * mask).sum() / n_tokens
        if not loss.isfinite():  # the Trainer would hide it from the logs and go on
            raise RuntimeError("The loss is nan or inf, stopping.")
        return loss
