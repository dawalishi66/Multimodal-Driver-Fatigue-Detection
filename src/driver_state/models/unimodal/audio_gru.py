"""Mask-aware audio GRU baseline for the frozen DCPT six-class task.

The model never treats padding as content: invalid feature vectors are zeroed
before projection, packed sequences stop at the last valid token, and all three
pooling paths use the valid mask. This is stricter than the historical baseline,
whose right-to-left GRU state could depend on trailing padding.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from numbers import Real

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class AudioGRUBaseline(nn.Module):
    """Project PANNs tokens, encode with BiGRU, and pool valid positions."""

    def __init__(
        self,
        *,
        input_dim: int = 2048,
        hidden_dim: int = 192,
        dropout: float = 0.25,
        num_classes: int = 6,
        pooling: str = "mean_max_last",
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        for name, value in (
            ("input_dim", input_dim),
            ("hidden_dim", hidden_dim),
            ("num_classes", num_classes),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, Real)
            or not math.isfinite(float(dropout))
            or not 0.0 <= float(dropout) <= 1.0
        ):
            raise ValueError("dropout must be finite and in [0, 1]")
        if pooling != "mean_max_last":
            raise ValueError("pooling must be 'mean_max_last'")
        if not isinstance(bidirectional, bool):
            raise ValueError("bidirectional must be bool")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout_rate = float(dropout)
        self.num_classes = num_classes
        self.pooling = pooling
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=bidirectional,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * self.num_directions * 3, num_classes)

    @property
    def config(self) -> dict[str, object]:
        return {
            "model": type(self).__name__,
            "input_dim": self.input_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout_rate,
            "num_classes": self.num_classes,
            "pooling": self.pooling,
            "bidirectional": self.bidirectional,
            "mask_policy": "zero_invalid_before_projection_pack_to_last_valid_pool_valid_only",
        }

    def forward(
        self,
        inputs: Mapping[str, Tensor] | Tensor,
        valid_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        x, mask = self._validate_inputs(inputs, valid_mask)
        lengths = self._valid_lengths(mask)
        safe_x = torch.where(mask.unsqueeze(-1), x, torch.zeros_like(x))
        projected = self.proj(safe_x).masked_fill(~mask.unsqueeze(-1), 0.0)
        packed = pack_padded_sequence(
            projected,
            lengths.detach().to(device="cpu"),
            batch_first=True,
            enforce_sorted=False,
        )
        encoded_packed, _ = self.gru(packed)
        encoded, _ = pad_packed_sequence(
            encoded_packed,
            batch_first=True,
            total_length=x.shape[1],
        )
        encoded = encoded.masked_fill(~mask.unsqueeze(-1), 0.0)

        valid = mask.unsqueeze(-1)
        counts = valid.sum(dim=1, keepdim=True).to(dtype=encoded.dtype)
        mean_pool = encoded.sum(dim=1, keepdim=True) / counts
        floor = torch.finfo(encoded.dtype).min
        max_pool = encoded.masked_fill(~valid, floor).max(dim=1, keepdim=True).values
        last_index = torch.where(mask, torch.arange(mask.shape[1], device=mask.device), -1).max(dim=1).values
        last_pool = encoded[
            torch.arange(encoded.shape[0], device=encoded.device), last_index
        ].unsqueeze(1)
        pooled = torch.cat((mean_pool, max_pool, last_pool), dim=-1).squeeze(1)
        logits = self.head(self.dropout(pooled))
        if not torch.isfinite(logits).all().item():
            raise ValueError("audio model produced non-finite logits")
        return {"logits": logits}

    def _validate_inputs(
        self,
        inputs: Mapping[str, Tensor] | Tensor,
        valid_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        if isinstance(inputs, Mapping):
            missing = {"x", "valid_mask"} - set(inputs)
            if missing:
                raise ValueError(f"audio inputs are missing {sorted(missing)}")
            x = inputs["x"]
            mask = inputs["valid_mask"]
            if valid_mask is not None:
                raise ValueError("valid_mask must be supplied either inside inputs or separately")
            time_s = inputs.get("time_s")
            if time_s is not None and (
                not isinstance(time_s, Tensor)
                or not torch.is_floating_point(time_s)
                or not torch.isfinite(time_s).all().item()
            ):
                raise ValueError("time_s must be a finite floating Tensor when supplied")
        else:
            x = inputs
            mask = valid_mask
        if not isinstance(x, Tensor) or not isinstance(mask, Tensor):
            raise ValueError("x and valid_mask must be Tensors")
        if x.ndim != 3:
            raise ValueError("x must have shape [B, T, D]")
        if mask.shape != x.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("valid_mask must be bool and match x without its last axis")
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("x batch and time dimensions must be non-empty")
        if x.shape[2] != self.input_dim:
            raise ValueError(f"x feature dimension must be {self.input_dim}")
        if not torch.is_floating_point(x):
            raise ValueError("x must be a floating Tensor")
        if mask.device != x.device:
            raise ValueError("x and valid_mask must be on the same device")
        if not torch.isfinite(x).all().item():
            raise ValueError("x must contain only finite values")
        if not mask.any(dim=1).all().item():
            raise ValueError("every sample must contain at least one valid token")
        return x, mask

    @staticmethod
    def _valid_lengths(mask: Tensor) -> Tensor:
        positions = torch.arange(mask.shape[1], device=mask.device)
        lengths = torch.where(mask, positions + 1, torch.zeros_like(positions)).max(dim=1).values
        if not (lengths > 0).all().item():
            raise ValueError("every sample must contain at least one valid token")
        return lengths
