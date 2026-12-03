import math
import torch
import torch.nn as nn
from typing import Tuple


class RoPE(nn.Module):
    def __init__(self, dim: int, max_seq_len: int = 2048, theta: float = 10000.0):
        super().__init__()
        if dim <= 0 or dim % 2 or max_seq_len <= 0 or not math.isfinite(theta) or not theta > 0:
            raise ValueError("RoPE requires even positive dim, positive length and theta")
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.theta = theta

        # Precompute freqs_cis
        freqs = 1.0 / (self.theta ** (torch.arange(0, self.dim, 2)[: (self.dim // 2)].float() / self.dim))
        t = torch.arange(self.max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        freqs_cis = torch.polar(torch.ones_like(freqs), freqs)  # complex64
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0, position_ids=None) -> torch.Tensor:
        """
        x shape: (batch, seq_len, num_heads, head_dim)
        """
        seq_len = x.size(1)
        if x.size(-1) != self.dim or start_pos < 0 or (position_ids is None and start_pos + seq_len > self.max_seq_len):
            raise ValueError("RoPE dimension or position exceeds configured bounds")
        if position_ids is None:
            freqs_cis = self.freqs_cis[start_pos : start_pos + seq_len].unsqueeze(0).unsqueeze(2)
        else:
            if (position_ids.shape != x.shape[:2] or position_ids.device != x.device
                    or position_ids.dtype not in (torch.int32, torch.int64)):
                raise ValueError("position_ids must be an integer (batch, sequence) tensor on the input device")
            if bool(((position_ids < 0) | (position_ids >= self.max_seq_len)).any()):
                raise ValueError("Position exceeds configured context")
            freqs_cis = self.freqs_cis[position_ids].unsqueeze(2)

        # Reshape x to complex numbers
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))

        # Broadcast freqs_cis to (1, seq_len, 1, head_dim // 2)

        # Apply rotation
        x_out = torch.view_as_real(x_complex * freqs_cis).flatten(3)
        return x_out.type_as(x)
