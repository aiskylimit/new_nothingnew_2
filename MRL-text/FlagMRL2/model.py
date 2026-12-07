"""Model wrapper and checkpoint I/O for FlagMRL-2."""

import json
import logging
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel

from FlagMRL2.flagmrl_2 import FlagMRL2Basis
from utils.pooling import mean_pooling


def pool_hidden(hidden, attention_mask, pooling):
    if pooling == "cls":
        return hidden[:, 0, :].float()
    if pooling == "mean":
        return mean_pooling(hidden, attention_mask)
    raise ValueError("pooling must be cls or mean.")


def orthogonality_error(U: torch.Tensor) -> float:
    with torch.no_grad():
        U_f = U.detach().float()
        eye = torch.eye(U_f.size(1), device=U_f.device, dtype=torch.float32)
        return float((U_f.T @ U_f - eye).abs().max().item())


class FlagMRL2TextModel(nn.Module):
    def __init__(self, encoder: nn.Module, basis: FlagMRL2Basis, pooling: str = "mean"):
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be cls or mean.")
        self.encoder = encoder
        self.basis = basis
        self.embedding_pooling = pooling

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    @property
    def config(self):
        return self.encoder.config

    def forward(self, *args, **kwargs):
        kwargs["return_dict"] = True
        return self.encoder(*args, **kwargs)

    def encode(self, features):
        output = self(**features)
        return pool_hidden(output.last_hidden_state, features["attention_mask"], self.embedding_pooling)

    def project_embeddings(self, embeddings: torch.Tensor, target_dim=None) -> torch.Tensor:
        with torch.amp.autocast(device_type=embeddings.device.type, enabled=False):
            return self.basis.project(embeddings.float(), target_dim=target_dim)

    def sentence_embeddings(self, input_ids, attention_mask, dim=None, **kwargs):
        pooled = self.encode({"input_ids": input_ids, "attention_mask": attention_mask, **kwargs})
        dim = pooled.size(-1) if dim is None else dim
        if isinstance(dim, bool) or not isinstance(dim, int) or not 0 < dim <= pooled.size(-1):
            raise ValueError("dim must be an integer in [1, hidden_size].")
        return self.project_embeddings(pooled, target_dim=dim)

    def save_pretrained(self, output_dir, tokenizer=None, *, logger=None):
        logger = logger or logging.getLogger(__name__)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Checkpoint: saving encoder to %s", output_dir / "encoder")
        self.encoder.save_pretrained(output_dir / "encoder")
        logger.info("Checkpoint: encoder saved")
        if tokenizer is not None:
            logger.info("Checkpoint: saving tokenizer to %s", output_dir)
            tokenizer.save_pretrained(output_dir)
            logger.info("Checkpoint: tokenizer saved")
        metadata = {
            "format_version": 1,
            "method": "flag_mrl_2",
            "pooling": self.embedding_pooling,
            "dim": self.basis.dim,
            "m_dims": self.basis.m_dims,
            "tau": self.basis.tau,
            "lr_u": self.basis.lr_u,
            "eps": self.basis.eps,
        }
        logger.info("Checkpoint: writing flagmrl2_config.json")
        (output_dir / "flagmrl2_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        logger.info("Checkpoint: writing flagmrl2_basis.pt (basis device=%s)", self.basis.U.device)
        torch.save(self.basis.state_dict(), output_dir / "flagmrl2_basis.pt")
        logger.info("Checkpoint: all files saved to %s", output_dir)

    @classmethod
    def from_pretrained(cls, checkpoint_dir, **encoder_kwargs):
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "flagmrl2_config.json").read_text())
        if metadata.get("format_version") != 1 or metadata.get("pooling") not in {"cls", "mean"}:
            raise ValueError("Unsupported FlagMRL-2 checkpoint format or pooling.")
        encoder_kwargs["local_files_only"] = True
        encoder_kwargs.setdefault("trust_remote_code", True)
        encoder_kwargs.setdefault("use_kernels", False)
        encoder = AutoModel.from_pretrained(checkpoint_dir / "encoder", **encoder_kwargs)
        if encoder.config.hidden_size != metadata["dim"]:
            raise ValueError("Encoder hidden size does not match the saved FlagMRL-2 basis.")
        basis = FlagMRL2Basis(
            dim=metadata["dim"],
            m_dims=metadata["m_dims"],
            tau=metadata["tau"],
            lr_u=metadata["lr_u"],
            eps=metadata["eps"],
        )
        state = torch.load(checkpoint_dir / "flagmrl2_basis.pt", map_location="cpu", weights_only=True)
        if ("U" not in state or state["U"].shape != basis.U.shape
                or not torch.isfinite(state["U"]).all()
                or orthogonality_error(state["U"]) > 1e-3):
            raise ValueError("Invalid FlagMRL-2 orthogonal basis in checkpoint.")
        basis.load_state_dict(state, strict=True)
        return cls(encoder, basis, pooling=metadata["pooling"]).eval()
