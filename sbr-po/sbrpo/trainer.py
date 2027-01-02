"""SBR-PO trainer: the official INTUITOR trainer with a different advantage.

Sampling, KL penalty to the initial model, log-probs and data flow are inherited unchanged. The
official GRPO and INTUITOR trainers share that code too, so the rows of Table 1 differ only in the
reward and in the advantage. One addition: sbr_kl_cap.
"""

import json
import os
import time
from dataclasses import dataclass, field
from functools import wraps

import torch
import torch.nn.functional as F
from accelerate.utils import gather
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint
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
    sbr_loss_group: int = field(
        default=4,
        metadata={"help": "The loss is averaged over the tokens of this many responses, then over these groups. 4 as in "
                  "the paper. per_device_train_batch_size only sets how much the GPU computes at once."},
    )
    sbr_kl_cap: float = field(
        default=5.0,
        metadata={"help": "The KL penalty to the initial model contains exp(log pi_0 - log pi). Above this log-ratio it goes "
                  "on as a straight line: one unlikely token gave grad_norm 3571 instead of 0.07. 0 = off, as in the paper"},
    )
    sbr_free_gb: float = field(default=15.0, metadata={"help": "GPU memory that must stay free in the largest batch"})


def pack(prompt_len, completion_len, n):
    """Splits responses into n batches of similar padded size, similar lengths together. Returns n lists of rows.

    The largest batch is never larger than len / n responses of the maximum length.
    """
    order = sorted(range(len(prompt_len)), key=lambda i: (completion_len[i], prompt_len[i]))

    def split(limit):
        batches, p, c = [[]], 0, 0
        for i in order:
            p, c = max(p, prompt_len[i]), max(c, completion_len[i])
            if batches[-1] and (len(batches[-1]) + 1) * (p + c) > limit:
                batches.append([])
                p, c = prompt_len[i], completion_len[i]
            batches[-1].append(i)
        return batches

    low, high = 0, len(order) * (max(prompt_len) + max(completion_len))
    while high - low > 1:  # the smallest limit that needs at most n batches
        mid = (low + high) // 2
        low, high = (low, mid) if len(split(mid)) <= n else (mid, high)
    batches = split(high)
    while len(batches) < n:  # every process needs exactly n
        k = max(range(len(batches)), key=lambda j: len(batches[j]))
        half = len(batches[k]) // 2
        batches[k : k + 1] = [batches[k][:half], batches[k][half:]]
    return batches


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
                f"it was {max(means):.3f}. Use fewer updates per rollout or a larger tau."
            )


class MetricsFile(TrainerCallback):
    """Appends every log line to metrics.jsonl, so that the progress can be read during the run."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            with open(os.path.join(args.output_dir, "metrics.jsonl"), "a") as f:
                f.write(json.dumps({"step": state.global_step, "time": round(time.time()), **logs}) + "\n")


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
        self._in_rollout, self._tokens = False, None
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
            return super()._get_per_token_self_certainty(model, input_ids, attention_mask, logits_to_keep, 4)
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
        self._log_advantages(r, delta, adv)
        n = adv.numel() // self.accelerator.num_processes
        return adv.flatten()[self.accelerator.process_index * n :][:n]

    def _log_advantages(self, r, delta, adv):
        """How far the policy moved on these rollouts, and how much that changes the advantages."""
        args = self.args
        log = self._metrics["train" if self.model.training else "eval"]
        mixed = r.max(dim=1).values > r.min(dim=1).values  # the other prompts have no gradient
        log["sbr/reward"].append(r.mean().item())
        log["sbr/adv_absmax"].append(adv.abs().max().item())
        log["sbr/equal_reward_groups"].append((~mixed).float().mean().item())
        std = gap = change = cosine = 0.0
        if mixed.any():
            r, delta, adv = r[mixed], delta[mixed], adv[mixed]
            std = delta.std(dim=1).mean().item()
            high = (r > r.mean(dim=1, keepdim=True)).to(delta)
            # > 0: the good responses became more likely than the bad ones since the rollout. Target: about 1 / tau.
            gap = ((delta * high).sum(1) / high.sum(1) - (delta * (1 - high)).sum(1) / (1 - high).sum(1)).mean().item()
            if args.sbr_advantage == "sbr":
                start = sbr_advantage(r, delta * 0, args.sbr_gamma, args.sbr_tau, args.sbr_generator, args.sbr_prompt_weight)
                change = ((adv - start).norm() / start.norm()).item()
            cosine = F.cosine_similarity(adv.flatten().float(), grpo_advantage(r).flatten().float(), dim=0).item()
        log["sbr/delta_std"].append(std)
        log["sbr/delta_gap"].append(gap)
        log["sbr/adv_change"].append(change)  # 0 = the trust region does nothing
        log["sbr/cos_grpo"].append(cosine)  # 1 = same direction as GRPO's advantages

    def _generate_and_score_completions(self, inputs):
        self._in_rollout = True
        try:
            batch = super()._generate_and_score_completions(inputs)
        finally:
            self._in_rollout = False
        device = self.accelerator.device
        self._rewards = self._group_rewards(batch)
        # The model has not moved since the rollouts, so delta = 0.
        batch["advantages"] = self._local_advantages(torch.zeros(len(inputs), device=device))
        self._deltas = []
        if self.args.sbr_advantage == "sbr" and self.num_iterations > 1 and self.model.training:
            r, n = self._rewards, len(inputs)
            mixed = (r.max(dim=1).values > r.min(dim=1).values).repeat_interleave(r.size(1))
            self._signal = mixed[self.accelerator.process_index * n :][:n].nonzero().flatten()  # local rows with a gradient
            self._rollout = {k: batch[k] for k in ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask")}
            self._old_logps = self._response_logps()
            # Every 10th rollout also in bf16, to see how much of delta would be rounding noise.
            check = self.state.global_step // self.num_iterations % 10 == 0
            self._old_logps_bf16 = self._response_logps(exact=False) if check else None
        self._about = self._describe(batch, inputs) if self.model.training else None
        if self.num_iterations == 1:
            self._save_rollout()
        if self.accelerator.is_main_process:
            self._save_samples(batch)
        return batch

    # ---- delta ----

    @torch.no_grad()
    def _response_logps(self, exact=True):
        """Summed log-prob of every local response at the current theta, 0 for prompts without a gradient.

        exact: in fp32. In bf16 the rounding errors alone give sums that differ by 0.3-0.4 after any change of the weights,
        as much as the policy moves in one step.
        """
        b, rows = self._rollout, self._signal
        out = torch.zeros(len(b["prompt_ids"]), dtype=torch.float64, device=rows.device)
        if len(rows) == 0:
            return out
        ids = torch.cat([b["prompt_ids"][rows], b["completion_ids"][rows]], dim=1)
        mask = torch.cat([b["prompt_mask"][rows], b["completion_mask"][rows]], dim=1)
        logps = self._packed_logps(
            self.model, ids, mask, b["completion_ids"].size(1), self.args.per_device_train_batch_size, fp32=exact
        )
        out[rows] = (logps.double() * b["completion_mask"][rows]).sum(dim=1)
        return out

    def _describe(self, batch, inputs):
        """What rollouts.jsonl keeps of each prompt: its row in the training file, and lengths of its responses."""
        K = self.num_generations
        finished = (batch["completion_ids"] == self.processing_class.eos_token_id).any(dim=1)
        row = torch.tensor([x.get("row", -1) for x in inputs], device=finished.device)
        columns = gather(torch.stack([row, batch["completion_mask"].sum(1), (~finished).long()], dim=1)).view(-1, K, 3)
        return {
            "step": self.state.global_step, "row": columns[:, 0, 0].tolist(), "reward": self._rewards.tolist(),
            "tokens": columns[:, :, 1].tolist(), "cut": columns[:, :, 2].tolist(),
        }

    def _save_rollout(self):
        """One line per rollout: every reward, length and delta. sbrpo/analyze.py reads it."""
        if self.accelerator.is_main_process and self._about:
            with open(os.path.join(self.args.output_dir, "rollouts.jsonl"), "a") as f:
                f.write(json.dumps({**self._about, "delta": self._deltas}, separators=(",", ":")) + "\n")

    def _save_samples(self, batch, n=2):
        """The first two responses of every rollout, to read what the model writes."""
        row = {"step": self.state.global_step, "prompt": self._decode(batch["prompt_ids"][:1])[0]}
        row["responses"] = self._decode(batch["completion_ids"][:n])
        row["reward"] = self._rewards.flatten()[:n].tolist()
        with open(os.path.join(self.args.output_dir, "samples.jsonl"), "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _decode(self, ids):
        return self.processing_class.batch_decode(ids, skip_special_tokens=True)

    # ---- full use of the GPU: no padding, large batches. The gradient is the same as with batches of 4. ----

    def _get_per_token_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None):
        """Same values as the parent, 0 at padding. Only real tokens reach the vocabulary layer, a few at a time."""
        if self.args.sbr_advantage != "sbr":
            return super()._get_per_token_logps(model, input_ids, attention_mask, logits_to_keep, batch_size)
        if self._in_rollout and model is self.model:
            return None  # the parent's log-probs of the rollout policy in bf16: _response_logps replaces them
        return self._packed_logps(model, input_ids, attention_mask, logits_to_keep, batch_size)

    def _packed_logps(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None, fp32=False):
        C, n = logits_to_keep, input_ids.size(0)
        P = input_ids.size(1) - C
        prompt_len = attention_mask[:, :P].sum(1).tolist()
        completion_len = attention_mask[:, P:].sum(1).tolist()
        batches = pack(prompt_len, completion_len, -(-n // batch_size)) if batch_size and batch_size < n else [list(range(n))]
        out = None
        module = self.accelerator.unwrap_model(model)
        head, call = module.get_output_embeddings(), model
        if fp32:
            weights = {k: p.detach().float() for k, p in module.named_parameters()}
            call = lambda **kw: functional_call(module, weights, kwargs=kw)
        for rows in batches:
            p, c = max(prompt_len[i] for i in rows), max(1, max(completion_len[i] for i in rows))
            window = slice(P - p, P + c)
            ids, mask = input_ids[rows, window], attention_mask[rows, window]
            head.forward = lambda hidden: hidden  # the model then returns hidden states instead of logits
            try:
                hidden = call(input_ids=ids, attention_mask=mask, logits_to_keep=c + 1).logits[:, :-1]
            finally:
                del head.forward
            if fp32 and hidden.dtype != torch.float32:
                raise RuntimeError(f"delta must be computed in fp32, the model returned {hidden.dtype}")
            real = mask[:, p:].bool()
            hidden, targets = hidden[real], ids[:, p:][real]
            parts = [
                checkpoint(self._token_logps, h, t, head.weight, use_reentrant=False)
                for h, t in zip(hidden.split(2048), targets.split(2048))
            ]
            values = torch.cat(parts) if parts else hidden.new_zeros(0, dtype=torch.float32)
            if out is None:
                out = values.new_zeros(n, C)
            r, t = real.nonzero(as_tuple=True)
            out = out.index_put((torch.tensor(rows, device=r.device)[r], t), values)
        return out

    def _token_logps(self, hidden, targets, weight):
        with torch.autocast(hidden.device.type, enabled=False):
            logits = F.linear(hidden.float(), weight.float()) / self.temperature
            return -F.cross_entropy(logits, targets, reduction="none")

    def _pack_batch(self, batch):
        """Splits the local rollouts into the batches of one optimizer step."""
        mask, P = batch["completion_mask"], batch["prompt_ids"].size(1)
        tokens = mask.sum(1)
        group = self.args.sbr_loss_group
        batch["group_tokens"] = tokens.view(-1, group).sum(1).clamp(min=1).repeat_interleave(group)
        prompt_len, completion_len = batch["prompt_mask"].sum(1).tolist(), tokens.tolist()
        self._rows, out = pack(prompt_len, completion_len, self.args.gradient_accumulation_steps), []
        for rows in self._rows:
            p, c = max(prompt_len[i] for i in rows), max(1, max(completion_len[i] for i in rows))
            small = {}
            for key, value in batch.items():
                if value is not None:
                    value = value[rows]
                    if key.startswith("prompt_"):
                        value = value[:, P - p :]  # padded on the left
                    elif value.dim() == 2:
                        value = value[:, :c]  # padded on the right
                small[key] = value
            out.append(small)
        return out

    def get_train_dataloader(self):
        # When resuming, the Trainer takes the batch size from the checkpoint. It is smaller now if memory was short.
        self._train_batch_size = self.args.per_device_train_batch_size
        return super().get_train_dataloader()

    def _prepare_inputs(self, accumulated_local_batch):
        if self.args.sbr_advantage != "sbr" or not self.model.training:
            return super()._prepare_inputs(accumulated_local_batch)
        accum = self.args.gradient_accumulation_steps
        if self._step == 0:
            self._check_memory()
        if self._step % (accum * self.num_iterations) == 0 or self._buffered_inputs is None:
            start = time.time()
            self._buffered_inputs = self._pack_batch(self._generate_and_score_completions(accumulated_local_batch))
            self._metrics["train"]["sbr/rollout_seconds"].append(time.time() - start)
        elif self._step % accum == 0:  # a new optimizer step on rollouts that were already used
            self._refresh_advantages()
        inputs = self._buffered_inputs[self._step % accum]
        self._step += 1
        return inputs

    def _check_memory(self):
        """Runs the largest possible batch once, so that a lack of memory shows now and not after hours."""
        args, device = self.args, self.accelerator.device
        if device.type != "cuda":
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            if args.num_iterations > 1:
                self._largest_fp32_batch()
            grads = self._largest_batch()
            free = torch.cuda.mem_get_info()[0] / 1e9
            del grads
        except torch.OutOfMemoryError:
            free = 0.0
        torch.cuda.empty_cache()
        free = gather(torch.tensor([free], device=device)).min().item()
        n = args.per_device_train_batch_size
        if free < args.sbr_free_gb:
            raise RuntimeError(f"CUDA out of memory in the test: {free:.0f} GB free with {n} responses at once.")
        if self.accelerator.is_main_process:
            print(f"Memory test passed: {n} responses at once, {free:.0f} GB still free", flush=True)

    def _largest_batch(self):
        """Forward and backward of per_device_train_batch_size responses of the maximum length. Changes nothing."""
        args, device = self.args, self.accelerator.device
        n, P, C = args.per_device_train_batch_size, self.max_prompt_length or 512, self.max_completion_length
        ones = torch.ones(n, P + C, dtype=torch.long, device=device)
        batch = {
            "prompt_ids": ones[:, :P] * 100, "prompt_mask": ones[:, :P], "completion_ids": ones[:, P:] * 100,
            "completion_mask": ones[:, P:], "advantages": torch.ones(n, device=device),
            "ref_per_token_logps": torch.zeros(n, C, device=device), "group_tokens": ones[:, 0] * C,
        }
        params = [p for p in self.model.parameters() if p.requires_grad]
        return torch.autograd.grad(self._compute_loss(self.model_wrapped, batch, log=False), params)

    @torch.no_grad()
    def _largest_fp32_batch(self):
        n, P, C = self.args.per_device_train_batch_size, self.max_prompt_length or 512, self.max_completion_length
        ones = torch.ones(n, P + C, dtype=torch.long, device=self.accelerator.device)
        self._packed_logps(self.model, ones * 100, ones, C, fp32=True)

    def _refresh_advantages(self):
        """Algorithm 1, line 3-4: recompute delta and the advantages at the current theta."""
        delta = self._response_logps() - self._old_logps
        advantages = self._local_advantages(delta)
        everyone = gather(delta).view_as(self._rewards)
        self._deltas.append([[round(x, 3) for x in group] for group in everyone.tolist()])
        if self._old_logps_bf16 is not None:
            noisy = gather(self._response_logps(exact=False) - self._old_logps_bf16).view_as(everyone)
            mixed = self._rewards.max(dim=1).values > self._rewards.min(dim=1).values
            if mixed.any():
                self._metrics["train"]["sbr/delta_std_bf16"].append(noisy[mixed].std(dim=1).mean().item())
                self._metrics["train"]["sbr/delta_bf16_error"].append((noisy - everyone)[mixed].std(dim=1).mean().item())
        if len(self._deltas) == self.num_iterations - 1:
            self._save_rollout()
        for rows, b in zip(self._rows, self._buffered_inputs):
            b["advantages"] = advantages[rows]

    # ---- loss ----

    def _compute_loss(self, model, inputs, log=True):
        if self.args.sbr_advantage == "grpo":
            return super()._compute_loss(model, inputs)
        # Algorithm 1, line 5: no importance ratio and no clipping. With num_iterations=1 the gradient is
        # the same function of the advantages as in the parent, whose ratio is then exactly 1.
        mask = inputs["completion_mask"]
        input_ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], dim=1)
        attention_mask = torch.cat([inputs["prompt_mask"], mask], dim=1)
        logps = self._get_per_token_logps(model, input_ids, attention_mask, mask.size(1))
        # Mean over the tokens of each group of 4 responses, then over the groups of the whole step: as in the paper,
        # whatever batch a response is in. The Trainer divides by gradient_accumulation_steps.
        weight = self.args.sbr_loss_group / self.args.per_device_train_batch_size / inputs["group_tokens"]
        mean = lambda x: ((x * mask).sum(dim=1) * weight).sum()
        loss = mean(-inputs["advantages"].unsqueeze(1) * logps)
        if self.beta != 0.0:  # KL penalty to the initial model, shared by every row of Table 1
            log_ratio = inputs["ref_per_token_logps"] - logps
            cap = self.args.sbr_kl_cap or float("inf")
            low = log_ratio.clamp(max=cap)
            kl = mean(torch.exp(low) * (1 + log_ratio - low) - log_ratio - 1)
            loss = loss + self.beta * kl
            if log:
                self._metrics["train"]["kl"].append(self.accelerator.gather_for_metrics(kl.detach()).nanmean().item())
                self._log_tokens(log_ratio.detach(), logps.detach(), mask)
        if not loss.isfinite():  # the Trainer would hide it from the logs and go on
            raise RuntimeError("The loss is nan or inf, stopping.")
        return loss

    def _log_tokens(self, log_ratio, logps, mask):
        """Over all tokens of one optimizer step: the largest log pi_0 - log pi, tokens above the cap, mean -log pi."""
        cap = self.args.sbr_kl_cap or float("inf")
        values = torch.stack([(logps * mask).sum(), mask.sum().to(logps), ((log_ratio > cap) * mask).sum().to(logps)]).double()
        top = (log_ratio * mask).max().double()
        if self._tokens is None:
            self._tokens = [values, top]
        else:
            self._tokens = [self._tokens[0] + values, torch.maximum(self._tokens[1], top)]
        if self._step % self.args.gradient_accumulation_steps == 0:  # the last batch of the step
            total, top = gather(self._tokens[0][None]).sum(0), gather(self._tokens[1][None]).max()
            self._tokens = None
            log = self._metrics["train"]
            log["kl_max_log_ratio"].append(top.item())
            log["kl_capped_tokens"].append(total[2].item())
            log["policy/nll"].append(-(total[0] / total[1]).item())  # falls towards 0 when the model loses its diversity
