"""Single-GPU text embedding training for FlagMRL-3 (Flag-Manifold InfoNCE + lambda * AUSD)."""

import argparse
import faulthandler
import json
import logging
import math
from pathlib import Path
import random
import sys
from time import perf_counter
from typing import Dict, List, Optional, Tuple

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from FlagMRL3.config import MODEL_CONFIGS
from FlagMRL3.flagmrl_3 import (
    VALID_REG_TYPES,
    VALID_RETRACTIONS,
    VALID_U_INITS,
    VALID_U_SCHEDULERS,
    FlagMRL3Basis,
    compute_u_lr,
    orthogonal_distance,
    resolve_dims,
)
from FlagMRL3.model import VALID_POOLINGS, FlagMRL3TextModel, load_pretrained_encoder, pool_hidden
from utils.data_preparation import (
    DATASET_NAME,
    add_training_data_args,
    batch_inputs,
    build_train_loader,
    validate_training_data_args,
)
from utils.model_paths import resolve_local_model
from utils.mteb_eval import add_eval_args, log_eval_summary, log_train_summary, validate_eval_args
from utils.scheduling import add_scheduler_args, build_scheduler, validate_scheduler_args


def validate_args(args) -> None:
    if args.epochs < 1 or args.batch_size < 2 or args.max_length < 1:
        raise ValueError("epochs and max_length must be positive; batch_size must be at least two.")
    for name in ("lr", "temperature", "rsd_temp", "basis_eps", "max_grad_norm"):
        val = getattr(args, name)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be positive and finite.")
    for name in ("lr_u", "lambda_ausd", "lambda_rsd", "weight_decay"):
        val = getattr(args, name)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be nonnegative and finite.")
    if not (0.0 <= args.beta1_u < 1.0 and 0.0 <= args.beta2_u < 1.0):
        raise ValueError("beta1_u and beta2_u must lie in [0, 1).")
    if args.basis_warmup_steps < 1 or args.basis_init_pairs < 2 or args.log_every < 1:
        raise ValueError("basis_warmup_steps >= 1, basis_init_pairs >= 2, and log_every >= 1 are required.")
    if args.lr_scheduler_type == "cosine_with_min_lr" and (
        not math.isfinite(args.min_lr) or not 0.0 <= args.min_lr <= args.lr
    ):
        raise ValueError("min_lr must be finite and in [0, lr].")
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("num_workers must be nonnegative and eval_batch_size must be positive.")
    if args.no_amp and args.precision not in {"auto", "fp32"}:
        raise ValueError("--no_amp cannot be combined with --precision fp16/bf16.")

    validate_scheduler_args(args)
    validate_training_data_args(args)
    validate_eval_args(args)
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())


def resolve_device_precision(
    device_name: Optional[str] = None,
    precision: str = "auto",
    no_amp: bool = False,
) -> Tuple[torch.device, str]:
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported training devices: cpu, cuda, or cuda:N.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        index = torch.cuda.current_device() if device.index is None else device.index
        if not 0 <= index < torch.cuda.device_count():
            raise ValueError(f"Invalid CUDA index {index}; visible GPUs: {torch.cuda.device_count()}.")
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)

    if no_amp:
        precision = "fp32"
    elif precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if device.type == "cuda" else "fp32"

    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError("precision must be auto, fp32, fp16, or bf16.")
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU training requires --precision fp32 or auto.")
    if device.type == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support BF16; use --precision fp16 or auto.")
    return device, precision


def configure_logging(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("FlagMRL3.train")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    for handler in logger.handlers[:]:
        handler.close()
        logger.removeHandler(handler)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "train.log", mode="w")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def build_encoder_optimizer(encoder: torch.nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for name, param in encoder.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
    )


@torch.no_grad()
def initialize_basis(
    args,
    encoder: torch.nn.Module,
    basis: FlagMRL3Basis,
    tokenizer,
    pairs,
    *,
    device: torch.device,
    amp_dtype: torch.dtype,
    amp_enabled: bool,
    logger: logging.Logger,
) -> Tuple[Dict[str, float], float]:
    """Run data-driven basis initialization ('contrastive', 'contrastive_iso', or 'warmup') before Epoch 1."""
    if args.u_init not in {"contrastive", "contrastive_iso", "warmup"}:
        u_eye = float(orthogonal_distance(basis.U).item())
        max_entry = float(basis.U.abs().max().item())
        logger.info("Basis init=%s | u_from_eye=%.4f | coherence_max_entry=%.4f", args.u_init, u_eye, max_entry)
        return {"init/u_from_eye": u_eye, "init/coherence_max_entry": max_entry}, 0.0

    t0 = perf_counter()
    total_pairs = len(pairs)
    sample_count = min(args.basis_init_pairs, total_pairs)
    gen = torch.Generator().manual_seed(args.seed)
    indices = (
        torch.randperm(total_pairs, generator=gen)[:sample_count].tolist()
        if sample_count < total_pairs
        else list(range(total_pairs))
    )

    encode_bsz = max(args.batch_size * 4, min(args.eval_batch_size, 512))

    def _encode_texts(texts: List[str]) -> torch.Tensor:
        chunks = []
        for start in range(0, len(texts), encode_bsz):
            features = tokenizer(
                texts[start : start + encode_bsz],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            )
            features = {k: v.to(device, non_blocking=device.type == "cuda") for k, v in features.items()}
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                hidden = encoder(**features, return_dict=True).last_hidden_state
                chunks.append(pool_hidden(hidden, features["attention_mask"], args.pooling).detach().float())
        return torch.cat(chunks, dim=0)

    was_training = encoder.training
    encoder.eval()
    try:
        q_pool = _encode_texts([pairs[i][0] for i in indices])
        p_pool = _encode_texts([pairs[i][1] for i in indices])
    finally:
        encoder.train(was_training)

    if args.u_init in {"contrastive", "contrastive_iso"}:
        iso_rank = args.basis_iso_rank if args.u_init == "contrastive_iso" else 0
        stats = basis.fit_contrastive_spectral(q_pool, p_pool, iso_rank=iso_rank, seed=args.seed)
    else:
        stats = basis.warmup_from_embeddings(
            q_pool, p_pool, warmup_steps=args.basis_warmup_steps, batch_size=args.batch_size, seed=args.seed
        )
    del q_pool, p_pool

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - t0
    if args.u_init in {"contrastive", "contrastive_iso"}:
        logger.info(
            "Contrastive Spectral Flag (%s, iso_rank=%d) initialized U_0 in %.2fs | pairs=%d | u_from_eye=%.4f | "
            "max_entry=%.4f | pos_eig_frac(d16=%.3f, d64=%.3f)",
            args.u_init,
            int(stats.get("init/iso_rank", 0)),
            elapsed,
            int(stats["init/num_pairs"]),
            stats["init/u_from_eye"],
            stats["init/coherence_max_entry"],
            stats["init/pos_eig_frac_d16"],
            stats["init/pos_eig_frac_d64"],
        )
    else:
        logger.info(
            "AUSD warmup initialized U_0 in %.2fs | pairs=%d | u_from_eye=%.4f",
            elapsed,
            int(stats["init/num_pairs"]),
            stats["init/u_from_eye"],
        )
    return stats, elapsed


def flush_step_metrics(
    pending: List[dict],
    log_handle,
    *,
    log_every: int,
    scaler_enabled: bool,
    skipped_steps: int,
    logger: logging.Logger,
) -> float:
    """Transfer buffered GPU scalar metrics in one `.cpu()` call, write JSONL, and log progress."""
    if not pending:
        return 0.0
    flat_tensors = [t for rec in pending for t in rec["tensors"]]
    host_values = torch.stack(flat_tensors).cpu().tolist()

    cursor = 0
    loss_sum = 0.0
    for rec in pending:
        keys = rec["keys"]
        t_map = dict(zip(keys, host_values[cursor : cursor + len(keys)]))
        cursor += len(keys)

        loss_val = float(t_map["loss"])
        gnorm_val = float(t_map["grad_norm"])
        if not math.isfinite(loss_val):
            raise FloatingPointError(f"Non-finite encoder loss at step={rec['step']}.")
        if not scaler_enabled and not math.isfinite(gnorm_val):
            raise FloatingPointError(f"Non-finite encoder gradients at step={rec['step']}.")

        values = {k: float(v) for k, v in t_map.items() if k not in {"loss", "grad_norm"}}
        values.update(
            loss=loss_val,
            epoch=rec["epoch"],
            step=rec["step"],
            batch_size=rec["batch_size"],
            optimizer_step=rec["optimizer_step"],
            optimizer_skipped=rec["optimizer_skipped"],
            lr=rec["lr"],
            grad_scale=rec["grad_scale"],
            grad_norm=gnorm_val if math.isfinite(gnorm_val) else None,
        )
        log_handle.write(json.dumps(values) + "\n")
        loss_sum += loss_val

        if rec["batch_in_epoch"] % log_every == 0:
            logger.info(
                "epoch=%d batch=%d loss=%.6f ausd=%.5f eta_u=%.4f u_delta=%.5f "
                "u_from_init=%.4f u_from_eye=%.4f lr=%.3g optimizer_steps=%d skipped=%d",
                rec["epoch"],
                rec["batch_in_epoch"],
                loss_val,
                values.get("flag/ausd_loss", 0.0),
                values.get("flag/eta_u", 0.0),
                values.get("flag/u_delta", 0.0),
                values.get("flag/u_from_init", 0.0),
                values.get("flag/u_from_eye", 0.0),
                rec["lr"],
                rec["optimizer_step"],
                skipped_steps,
            )
        if rec["step"] % 100 == 0:
            diag_dims = [d for d in (16, 32, 64, 128) if f"enc/nce_dim_{d}" in values]
            dim_str = " ".join(f"nce_d{d}={values[f'enc/nce_dim_{d}']:.4f}" for d in diag_dims)
            logger.info(
                "step=%d | eta_u=%.4f | u_from_init=%.4f | u_from_eye=%.4f | u_delta=%.5f | %s",
                rec["step"],
                values.get("flag/eta_u", 0.0),
                values.get("flag/u_from_init", 0.0),
                values.get("flag/u_from_eye", 0.0),
                values.get("flag/u_delta", 0.0),
                dim_str,
            )

    log_handle.flush()
    pending.clear()
    return loss_sum


def train(args) -> FlagMRL3TextModel:
    validate_args(args)
    device, precision = resolve_device_precision(args.device, args.precision, args.no_amp)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = configure_logging(output_dir)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        logger.info("GPU: %s | device=%s | precision=%s", torch.cuda.get_device_name(device), device, precision)
    else:
        logger.info("Device: CPU | precision=%s", precision)

    model_name = resolve_local_model(args.model_name or MODEL_CONFIGS[args.model_key]["model_name"])
    logger.info(
        "Model: %s | method: flag_mrl_3 | u_init: %s | lr_u: %s (%s) | reg_type: %s (lam_ausd=%s, lam_rsd=%s, rsd_temp=%s) | data: %s | output: %s",
        model_name,
        args.u_init,
        args.lr_u,
        args.u_scheduler,
        args.reg_type,
        args.lambda_ausd,
        args.lambda_rsd,
        args.rsd_temp,
        args.data_path or DATASET_NAME,
        output_dir,
    )

    loader, tokenizer = build_train_loader(
        args.data_path,
        model_name,
        args.max_length,
        args.batch_size,
        args.num_workers,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
    )
    logger.info("Training pairs: %s", loader.dataset.metadata)

    encoder = load_pretrained_encoder(model_name, fp32=True).to(device)
    if args.gradient_checkpointing:
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(encoder.config, "use_cache"):
        encoder.config.use_cache = False

    m_dims = resolve_dims(encoder.config.hidden_size, args.matryoshka_dims)
    basis = FlagMRL3Basis(
        dim=encoder.config.hidden_size,
        m_dims=m_dims,
        tau=args.temperature,
        lr_u=args.lr_u,
        reg_type=args.reg_type,
        lambda_ausd=args.lambda_ausd,
        lambda_rsd=args.lambda_rsd,
        rsd_temp=args.rsd_temp,
        beta1_u=args.beta1_u,
        beta2_u=args.beta2_u,
        eps=args.basis_eps,
        u_init=args.u_init,
        retraction=args.retraction,
        seed=args.seed,
    ).to(device)
    model = FlagMRL3TextModel(encoder, basis, pooling=args.pooling)

    optimizer = build_encoder_optimizer(encoder, args.lr, args.weight_decay)
    steps_per_epoch = len(loader) - int(len(loader.dataset) % args.batch_size == 1)
    total_steps = steps_per_epoch * args.epochs
    scheduler, warmup_steps = build_scheduler(
        optimizer, total_steps, args, scheduler_type=args.lr_scheduler_type, min_lr=args.min_lr
    )

    amp_enabled = precision != "fp32"
    amp_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")

    logger.info("Examples: %d | batches/epoch: %d | optimizer steps planned: %d", len(loader.dataset), steps_per_epoch, total_steps)
    logger.info("Dims: %s | ausd_dims: %s | batch_size: %d | max_length: %d", basis.m_dims, basis.ausd_dims, args.batch_size, args.max_length)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    train_start = perf_counter()

    init_stats, init_seconds = initialize_basis(
        args,
        encoder,
        basis,
        tokenizer,
        loader.dataset.pairs,
        device=device,
        amp_dtype=amp_dtype,
        amp_enabled=amp_enabled,
        logger=logger,
    )

    configuration = {
        **vars(args),
        "method": "flag_mrl_3",
        "loss_type": "flag_mrl_3_joint",
        "training_data": loader.dataset.metadata,
        "model_name": model_name,
        "matryoshka_dims": basis.m_dims,
        "ausd_dims": basis.ausd_dims,
        "pooling": model.embedding_pooling,
        "scheduler": args.lr_scheduler_type,
        "warmup_steps": warmup_steps,
        "basis_init_seconds": init_seconds,
        "basis_init_stats": init_stats,
        "min_lr": args.min_lr if args.lr_scheduler_type == "cosine_with_min_lr" else 0.0,
        "loss_reduction": "sum",
        "resolved_device": str(device),
        "resolved_precision": precision,
        "parameter_dtype": "float32",
        "torch_version": str(torch.__version__),
    }
    (output_dir / "training_config.json").write_text(json.dumps(configuration, indent=2) + "\n")

    global_step = 0
    optimizer_steps = 0
    total_samples = 0
    train_step_seconds = 0.0
    pending_metrics: List[dict] = []

    with (output_dir / "training_metrics.jsonl").open("w") as log_file:
        for epoch in range(args.epochs):
            model.train()
            loss_sum, batches, skipped_steps = 0.0, 0, 0
            epoch_start = perf_counter()

            for batch in loader:
                if batch["anchor"]["input_ids"].size(0) < 2:
                    continue
                step_idx = global_step
                global_step += 1

                first, second = batch_inputs(batch, 1, device), batch_inputs(batch, 2, device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                    e_q = pool_hidden(
                        encoder(**first, return_dict=True).last_hidden_state, first["attention_mask"], args.pooling
                    )
                    e_p = pool_hidden(
                        encoder(**second, return_dict=True).last_hidden_state, second["attention_mask"], args.pooling
                    )

                enc_lr_scale = scheduler.get_last_lr()[0] / args.lr
                eta_u = compute_u_lr(
                    step_idx,
                    total_steps,
                    args.lr_u,
                    scheduler_type=args.u_scheduler,
                    encoder_lr_scale=enc_lr_scale,
                )

                loss_enc, enc_logs, U_leaf = basis.compute_encoder_loss(e_q, e_p, require_u_grad=(eta_u > 0.0))

                optimizer.zero_grad(set_to_none=True)
                previous_scale = scaler.get_scale()
                scaler.scale(loss_enc).backward()
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(encoder.parameters(), args.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer_skipped = scaler.get_scale() < previous_scale
                else:
                    optimizer.step()
                    optimizer_skipped = False

                if not optimizer_skipped:
                    scheduler.step()
                    optimizer_steps += 1
                    H_nce = None
                    if U_leaf is not None and U_leaf.grad is not None:
                        H_nce = U_leaf.grad / float(previous_scale) if scaler.is_enabled() else U_leaf.grad
                    u_logs = basis.step_basis(H_nce, e_q, e_p, eta_u=eta_u)
                else:
                    skipped_steps += 1
                    u_logs = basis.step_basis(None, e_q, e_p, eta_u=0.0)

                batches += 1
                total_samples += int(e_q.size(0))

                gnorm_t = (
                    grad_norm.detach().float().reshape(())
                    if isinstance(grad_norm, torch.Tensor)
                    else torch.tensor(float(grad_norm), device=device, dtype=torch.float32)
                )
                merged = {"loss": loss_enc.detach().float().reshape(()), "grad_norm": gnorm_t, **u_logs, **enc_logs}
                keys = sorted(merged.keys())
                pending_metrics.append(
                    {
                        "keys": keys,
                        "tensors": [merged[k].detach().float().reshape(()) for k in keys],
                        "epoch": epoch + 1,
                        "step": global_step,
                        "batch_in_epoch": batches,
                        "batch_size": int(e_q.size(0)),
                        "optimizer_step": optimizer_steps,
                        "optimizer_skipped": optimizer_skipped,
                        "lr": float(optimizer.param_groups[0]["lr"]),
                        "grad_scale": float(scaler.get_scale()),
                    }
                )
                if batches % args.log_every == 0 or global_step % 100 == 0:
                    loss_sum += flush_step_metrics(
                        pending_metrics,
                        log_file,
                        log_every=args.log_every,
                        scaler_enabled=scaler.is_enabled(),
                        skipped_steps=skipped_steps,
                        logger=logger,
                    )

            loss_sum += flush_step_metrics(
                pending_metrics,
                log_file,
                log_every=args.log_every,
                scaler_enabled=scaler.is_enabled(),
                skipped_steps=skipped_steps,
                logger=logger,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_step_seconds += perf_counter() - epoch_start

            logger.info("Saving checkpoint for epoch %d; stack traces every 120s if saving stalls", epoch + 1)
            faulthandler.dump_traceback_later(120, repeat=True)
            try:
                model.save_pretrained(output_dir, tokenizer, logger=logger)
            finally:
                faulthandler.cancel_dump_traceback_later()
            logger.info(
                "Epoch %d complete | mean_loss=%.6f | skipped optimizer steps=%d | saved %s",
                epoch + 1,
                loss_sum / max(batches, 1),
                skipped_steps,
                output_dir,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = perf_counter() - train_start
    log_train_summary(
        logger,
        device,
        train_seconds,
        total_samples,
        global_step,
        output_dir=output_dir,
        step_seconds=train_step_seconds,
    )

    if args.run_eval:
        from FlagMRL3.eval import evaluate_model

        optimizer.zero_grad(set_to_none=True)
        logger.info("Evaluating final epoch %d", args.epochs)
        eval_start = perf_counter()
        eval_results = evaluate_model(
            model,
            tokenizer,
            basis.m_dims,
            output_dir,
            epoch=args.epochs,
            eval_tasks=args.eval_tasks,
            eval_splits=args.eval_splits,
            eval_languages=args.eval_languages,
            batch_size=args.eval_batch_size,
            max_length=args.eval_max_length,
            seed=args.seed,
            eval_data_dir=args.eval_data_dir,
            eval_precision=args.eval_precision,
        )
        log_eval_summary(logger, eval_results, perf_counter() - eval_start)
    return model


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--model_name", help="Local encoder directory or supported offline repo ID")
    source.add_argument("--model_key", choices=list(MODEL_CONFIGS))

    add_training_data_args(parser)
    parser.add_argument("--output_dir", default="checkpoints/FlagMRL3")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    add_scheduler_args(parser)
    parser.set_defaults(warmup_ratio=0.1)
    parser.add_argument("--lr_scheduler_type", choices=["cosine", "cosine_with_min_lr"], default="cosine")
    parser.add_argument("--min_lr", type=float, default=0.0)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--pooling", choices=list(VALID_POOLINGS), default="mean")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--matryoshka_dims", type=int, nargs="+", default=None)
    parser.add_argument("--temperature", type=float, default=0.05)

    # Flag-Manifold Riemannian optimization: L_NCE + optional regularizer (--reg_type ausd | rsd | none)
    parser.add_argument("--lr_u", type=float, default=0.02, help="Riemannian RMS-Momentum step size for basis U")
    parser.add_argument("--reg_type", choices=list(VALID_REG_TYPES), default="ausd", help="Auxiliary regularizer type: ausd (basis-only MSE), ausd_joint (joint encoder+basis MSE), rsd (joint KL self-distillation), or none")
    parser.add_argument("--lambda_ausd", type=float, default=0.0, help="Weight on AUSD regularizer when --reg_type=ausd or ausd_joint")
    parser.add_argument("--lambda_rsd", type=float, default=0.0, help="Weight on Cross-Dim Relational Self-Distillation KL when --reg_type=rsd")
    parser.add_argument("--rsd_temp", type=float, default=0.1, help="Softmax temperature for --reg_type=rsd teacher/student distributions")
    parser.add_argument("--beta1_u", type=float, default=0.9, help="First-moment decay for Riemannian momentum")
    parser.add_argument("--beta2_u", type=float, default=0.999, help="Second-moment decay for scalar RMS scaling")
    parser.add_argument("--u_init", choices=list(VALID_U_INITS), default="contrastive")
    parser.add_argument("--u_scheduler", choices=list(VALID_U_SCHEDULERS), default="coupled")
    parser.add_argument("--basis_init_pairs", type=int, default=5000, help="Training pairs cached for contrastive/warmup init")
    parser.add_argument("--basis_iso_rank", type=int, default=128, help="Leading semantic rank mixed isotropically when --u_init=contrastive_iso")
    parser.add_argument("--basis_warmup_steps", type=int, default=500, help="Warmup steps when --u_init=warmup")
    parser.add_argument("--retraction", choices=list(VALID_RETRACTIONS), default="newton_schulz")
    parser.add_argument("--basis_eps", type=float, default=1e-8)

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--log_every", type=int, default=10)
    add_eval_args(parser, training=True)
    return parser.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
