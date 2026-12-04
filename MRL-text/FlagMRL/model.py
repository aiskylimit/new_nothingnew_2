import json
import logging
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel

from .flag_math import orthogonality_error
from .loss import FlagProjector
from utils.pooling import mean_pooling


def pool_hidden(hidden, attention_mask, pooling):
    if pooling == "cls":
        return hidden[:, 0, :].float()
    if pooling == "mean":
        return mean_pooling(hidden, attention_mask)
    raise ValueError("pooling must be cls or mean.")


class FlagTextModel(nn.Module):
    def __init__(self, encoder, projector, pooling="mean"):
        super().__init__()
        if pooling not in {"cls", "mean"}:
            raise ValueError("pooling must be cls or mean.")
        self.encoder, self.projector = encoder, projector
        self.embedding_pooling = pooling

    @property
    def device(self):
        return next(self.encoder.parameters()).device

    @property
    def config(self):
        return self.encoder.config

    def forward(self, *args, **kwargs):
        kwargs["return_dict"] = True
        output = self.encoder(*args, **kwargs)
        # Apply the same basis before selecting CLS or taking a masked mean.
        output.last_hidden_state = self.projector(output.last_hidden_state)
        return output

    def sentence_embeddings(self, input_ids, attention_mask, dim=None, normalize=True, **kwargs):
        output = self(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        embeddings = pool_hidden(output.last_hidden_state, attention_mask, self.embedding_pooling)
        dim = embeddings.size(-1) if dim is None else dim
        if isinstance(dim, bool) or not isinstance(dim, int) or not 0 < dim <= embeddings.size(-1):
            raise ValueError("dim must be an integer in [1, hidden_size].")
        embeddings = embeddings[:, :dim]
        return F.normalize(embeddings, dim=-1) if normalize else embeddings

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
            "format_version": 1, "pooling": self.embedding_pooling, "dims": self.projector.dims,
            "full_dim": self.projector.U.size(0), "flag_lr": self.projector.lr,
            "flag_eps": self.projector.eps, "flag_lambda_neg": self.projector.lambda_neg,
            "flag_retraction": self.projector.retraction,
        }
        logger.info("Checkpoint: writing flag_config.json")
        (output_dir / "flag_config.json").write_text(json.dumps(metadata, indent=2) + "\n")
        logger.info("Checkpoint: writing flag_state.pt (projector device=%s)", self.projector.U.device)
        torch.save(self.projector.state_dict(), output_dir / "flag_state.pt")
        logger.info("Checkpoint: all files saved to %s", output_dir)

    @classmethod
    def from_pretrained(cls, checkpoint_dir, **encoder_kwargs):
        checkpoint_dir = Path(checkpoint_dir)
        metadata = json.loads((checkpoint_dir / "flag_config.json").read_text())
        if metadata.get("format_version") != 1 or metadata.get("pooling") not in {"cls", "mean"}:
            raise ValueError("Unsupported FlagMRL checkpoint format or pooling.")
        encoder_kwargs["local_files_only"] = True
        encoder_kwargs.setdefault("trust_remote_code", True)
        encoder_kwargs.setdefault("use_kernels", False)
        encoder = AutoModel.from_pretrained(checkpoint_dir / "encoder", **encoder_kwargs)
        if encoder.config.hidden_size != metadata["full_dim"]:
            raise ValueError("Encoder hidden size does not match the saved flag basis.")
        projector = FlagProjector(
            metadata["full_dim"], metadata["dims"], init="identity",
            lr=metadata["flag_lr"], eps=metadata["flag_eps"],
            lambda_neg=metadata["flag_lambda_neg"], retraction=metadata["flag_retraction"])
        state = torch.load(checkpoint_dir / "flag_state.pt", map_location="cpu", weights_only=True)
        if (state["U"].shape != projector.U.shape or not torch.isfinite(state["U"]).all()
                or orthogonality_error(state["U"]) > 1e-3
                or not torch.equal(state["a_col"].float(), projector.a_col)):
            raise ValueError("Invalid flag basis or coordinate weights in checkpoint.")
        projector.load_state_dict(state, strict=True)
        return cls(encoder, projector, pooling=metadata["pooling"]).eval()
