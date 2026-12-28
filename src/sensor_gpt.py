# src/sensor_gpt.py
"""
S7: decoder-only GPT-2-style transformer for smart-home sensor-event tokens.

Proposal S7 task: "Implement decoder-only GPT-2-style transformer (~12M params);
positional encoding; sensor embedding layer; unit tests".

Design (GPT-2, Radford et al. 2019, adapted to sensor tokens):
  * sensor embedding   : one learned vector per sensor_state token
  * temporal embedding : learned hour-of-day (24) and day-of-week (7) vectors
  * positional encoding: learned position vectors (GPT-2 uses learned positions)
  * the four embeddings are summed, as in the proof-of-concept model
  * N pre-LayerNorm blocks: causal multi-head self-attention + GELU MLP
  * final LayerNorm, then a linear head tied to the sensor embedding (GPT-2 weight tying)

The proof-of-concept model in transformer_model.py is left untouched so earlier
results stay reproducible. Differences that matter:
  * vocab_size and pad_id come from the household's vocabulary instead of the
    constants VOCAB_SIZE = 26 and padding id 0. In the current tokenizer the
    vocabulary is 24 (Aruba, Milan) or 18 (Cairo), with <PAD> and <UNK> appended
    last, so id 0 is a real sensor event.
  * pre-LayerNorm blocks, weight tying and GPT-2 initialisation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

N_HOURS = 24
N_DAYS = 7

# d_model, n_layers, n_heads, d_ff for each preset.
#   plan : sized to the proposal's "~12M params"
#   poc  : the dimensions of the proof-of-concept model (about 0.8M params)
PRESETS = {
    "plan": dict(d_model=384, n_layers=7, n_heads=6, d_ff=1536),
    "poc":  dict(d_model=128, n_layers=4, n_heads=4, d_ff=512),
}


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    pad_id: int
    block_size: int = 64          # longest input the model accepts
    d_model: int = 384
    n_layers: int = 7
    n_heads: int = 6
    d_ff: int = 1536
    dropout: float = 0.1
    n_hours: int = N_HOURS
    n_days: int = N_DAYS

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if not 0 <= self.pad_id < self.vocab_size:
            raise ValueError(f"pad_id {self.pad_id} is outside vocab of size {self.vocab_size}")


def make_config(vocab_size, pad_id, preset="plan", **overrides):
    """Build a config for one household. vocab_size = len(vocab), pad_id = vocab['<PAD>']."""
    if preset not in PRESETS:
        raise ValueError(f"unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    cfg = GPTConfig(vocab_size=vocab_size, pad_id=pad_id, **PRESETS[preset])
    return replace(cfg, **overrides) if overrides else cfg


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q, k, v = (t.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) for t in (q, k, v))
        # is_causal=True: position i attends only to positions 0..i
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_dropout if self.training else 0.0, is_causal=True
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.proj = nn.Linear(cfg.d_ff, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Pre-LayerNorm block: x + attn(LN(x)), then x + mlp(LN(x))."""

    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class SensorGPT(nn.Module):
    """
    Input : tokens [B, T], hours [B, T], days [B, T]   (T <= block_size)
    Output: logits [B, T, vocab_size]
            logits[b, t] is the distribution over the token at position t + 1.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_embed = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=cfg.pad_id)
        self.hour_embed = nn.Embedding(cfg.n_hours, cfg.d_model)
        self.day_embed = nn.Embedding(cfg.n_days, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok_embed.weight       # weight tying (GPT-2)

        self.apply(self._init_weights)
        # GPT-2: scale the output projection of each residual branch by 1/sqrt(2 * n_layers)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))
        with torch.no_grad():
            self.tok_embed.weight[cfg.pad_id].zero_()   # <PAD> starts as the zero vector

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _check_inputs(self, tokens, hours, days):
        cfg = self.cfg
        if not (tokens.shape == hours.shape == days.shape) or tokens.dim() != 2:
            raise ValueError("tokens, hours and days must all have shape [B, T]")
        if tokens.size(1) > cfg.block_size:
            raise ValueError(f"sequence length {tokens.size(1)} exceeds block_size {cfg.block_size}")
        if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
            raise ValueError(f"token ids must be in [0, {cfg.vocab_size - 1}]")
        if hours.min() < 0 or hours.max() >= cfg.n_hours:
            raise ValueError(f"hours must be in [0, {cfg.n_hours - 1}]")
        if days.min() < 0 or days.max() >= cfg.n_days:
            raise ValueError(f"days must be in [0, {cfg.n_days - 1}]")

    def forward(self, tokens, hours, days):
        self._check_inputs(tokens, hours, days)
        positions = torch.arange(tokens.size(1), device=tokens.device).unsqueeze(0)
        x = (self.tok_embed(tokens) + self.hour_embed(hours)
             + self.day_embed(days) + self.pos_embed(positions))
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))


def lm_loss(logits, targets, pad_id):
    """Mean next-token cross-entropy over targets that are not <PAD>."""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=pad_id
    )


def window_perplexity(logits, targets, pad_id):
    """
    Per-window perplexity PP(W) = exp(mean negative log-likelihood of the window's
    non-<PAD> target tokens). Returns a tensor of shape [B].
    """
    nll = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=pad_id, reduction="none")
    valid = (targets != pad_id).float()
    mean_nll = (nll * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
    return torch.exp(mean_nll)


def count_parameters(model, exclude_embeddings=False):
    """Trainable parameters. Tied weights are counted once."""
    skip = set()
    if exclude_embeddings:
        for m in (model.tok_embed, model.hour_embed, model.day_embed, model.pos_embed):
            skip.update(id(p) for p in m.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in skip)


if __name__ == "__main__":
    # Household vocabularies from the tokenizer: <PAD> and <UNK> are the last two ids.
    for household, vocab_size in (("Aruba / Milan", 24), ("Cairo", 18)):
        for preset in ("poc", "plan"):
            model = SensorGPT(make_config(vocab_size, pad_id=vocab_size - 2, preset=preset))
            print(f"{household:14s} vocab {vocab_size:2d}  preset {preset:4s}  "
                  f"parameters {count_parameters(model):>11,}")
