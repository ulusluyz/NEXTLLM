import math
import torch
import torch.nn as nn
from config import ModelConfig
from embeddings import TokenEmbedding
from rope import RoPE
from rmsnorm import RMSNorm
from transformer_block import TransformerBlock
from lm_head import LMHead


class NEXTModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.gradient_checkpointing = False
        self.activation_reprocessor = None

        self.tok_embeddings = TokenEmbedding(config.vocab_size, config.hidden_size)
        self.rope = RoPE(
            dim=config.head_dim,
            max_seq_len=config.max_seq_len,
            theta=config.rope_theta,
        )

        self.layers = nn.ModuleList([
            TransformerBlock(config, self.rope) for _ in range(config.num_layers)
        ])

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = LMHead(config.hidden_size, config.vocab_size)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.embedding.weight

        # Initialize weights with LLaMA/GPT style scheme
        self.apply(self._init_weights)

        # Scale residual projections once, after ordinary initialization.
        scaled_std = 0.02 / math.sqrt(2 * config.num_layers)
        for layer in self.layers:
            torch.nn.init.normal_(layer.attention.o_proj.weight, mean=0.0, std=scaled_std)
            torch.nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=scaled_std)

    def _init_weights(self, module: nn.Module):
        std = 0.02
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, LMHead):
            if not self.config.tie_embeddings:
                torch.nn.init.normal_(module.weight, mean=0.0, std=std)
        elif isinstance(module, RMSNorm):
            torch.nn.init.ones_(module.weight)

    def forward(self, input_ids: torch.Tensor, start_pos: int = 0,
                kv_cache=None, use_cache: bool = False, attention_mask=None, position_ids=None):
        """
        input_ids shape: (batch_size, seq_len)
        Returns logits (batch, sequence, vocabulary). With use_cache=True,
        returns (logits, per-layer KV cache); caching requires eval mode.
        attention_mask uses 1 for real tokens and 0 for padding, including cached
        positions. Logical RoPE positions are inferred from it for either padding side.
        """
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids must be a nonempty (batch, sequence) tensor")
        if use_cache and kv_cache is None and start_pos != 0:
            raise ValueError("A new KV cache must start at position zero")
        if kv_cache is not None:
            if not use_cache or len(kv_cache) != len(self.layers):
                raise ValueError("kv_cache requires use_cache and one entry per layer")
            start_pos = kv_cache[0][0].size(2)
            if any(entry[0].size(2) != start_pos for entry in kv_cache):
                raise ValueError("Inconsistent cache lengths")
        if self.activation_reprocessor is not None:
            if self.training:raise ValueError("Activation reprocessing is inference-only")
            if use_cache or kv_cache is not None:raise ValueError("Activation reprocessing requires full-prefix inference without KV cache")
        total_length = start_pos + input_ids.size(1)
        if total_length > self.config.max_seq_len:
            raise ValueError("Input and cache exceed the configured context")
        if attention_mask is not None:
            if attention_mask.shape != (input_ids.size(0), total_length) or attention_mask.device != input_ids.device:
                raise ValueError("attention_mask must be (batch, cached + current sequence) on the input device")
            if not bool(((attention_mask == 0) | (attention_mask == 1)).all()):
                raise ValueError("attention_mask must contain only 0/1 values")
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -input_ids.size(1):]
        x = self.tok_embeddings(input_ids)
        new_cache = []

        for i, layer in enumerate(self.layers):
            if self.gradient_checkpointing and self.training:
                if use_cache or kv_cache is not None:
                    raise ValueError("Gradient checkpointing cannot be combined with KV caching")
                from torch.utils.checkpoint import checkpoint
                def layer_forward(value, current_layer=layer):
                    return current_layer(value, start_pos=start_pos, use_cache=False,
                                         attention_mask=attention_mask, position_ids=position_ids)
                result = checkpoint(layer_forward, x, use_reentrant=False)
            else:
                result = layer(x, start_pos=start_pos,
                               kv_cache=kv_cache[i] if kv_cache is not None else None,
                               use_cache=use_cache, attention_mask=attention_mask,
                               position_ids=position_ids)
            if use_cache:
                x, cache = result
                new_cache.append(cache)
            else:
                x = result
            if self.activation_reprocessor is not None and self.activation_reprocessor.selected(i):
                x = self.activation_reprocessor(layer,x,layer_index=i,start_pos=start_pos,
                                               attention_mask=attention_mask,position_ids=position_ids)

        x = self.norm(x)
        logits = self.lm_head(x)
        return (logits, new_cache) if use_cache else logits

    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Returns total or non-embedding trainable parameter count.
        """
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding:
            n_params -= self.tok_embeddings.embedding.weight.numel()
        return n_params
