# src/transformer_model.py
import torch
import torch.nn as nn

VOCAB_SIZE  = 26
MAX_SEQ_LEN = 64
N_HOURS     = 24
N_DAYS      = 7
D_MODEL     = 128
N_HEADS     = 4
N_LAYERS    = 4
D_FF        = 512
DROPOUT     = 0.1

class TemporalEmbedding(nn.Module):
    """
    Combines four learned embeddings:
      1. token_embed  — which sensor event (0-25)
      2. hour_embed   — hour of day (0-23)
      3. day_embed    — day of week (0-6)
      4. pos_embed    — position in sequence (0-63)
    All four are summed. This is how the model knows
    WHAT happened, WHEN it happened, and WHERE in the
    sequence it sits.
    """
    def __init__(self):
        super().__init__()
        self.token_embed = nn.Embedding(VOCAB_SIZE,   D_MODEL, padding_idx=0)
        self.hour_embed  = nn.Embedding(N_HOURS,      D_MODEL)
        self.day_embed   = nn.Embedding(N_DAYS,       D_MODEL)
        self.pos_embed   = nn.Embedding(MAX_SEQ_LEN,  D_MODEL)
        self.dropout     = nn.Dropout(DROPOUT)

    def forward(self, tokens, hours, days):
        B, T = tokens.shape
        positions = torch.arange(T, device=tokens.device).unsqueeze(0)
        x = (self.token_embed(tokens)
           + self.hour_embed(hours)
           + self.day_embed(days)
           + self.pos_embed(positions))
        return self.dropout(x)


class TransformerBlock(nn.Module):
    """
    One transformer block = one layer of:
      - Multi-head self-attention (with causal mask)
      - Add & Norm
      - Feed-forward network (Linear → GELU → Linear)
      - Add & Norm
    The causal mask (triu with diagonal=1) is what
    enforces that position i can only attend to
    positions 0..i-1. Essential for real-time use.
    """
    def __init__(self):
        super().__init__()
        self.attn  = nn.MultiheadAttention(
            D_MODEL, N_HEADS, dropout=DROPOUT, batch_first=True
        )
        self.ff    = nn.Sequential(
            nn.Linear(D_MODEL, D_FF),
            nn.GELU(),
            nn.Linear(D_FF, D_MODEL),
            nn.Dropout(DROPOUT)
        )
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x):
        T = x.size(1)
        # Causal mask: upper triangle = True means "block this attention"
        mask = torch.triu(
            torch.ones(T, T, device=x.device), diagonal=1
        ).bool()
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)   # residual connection
        x = self.norm2(x + self.ff(x)) # residual connection
        return x


class SensorTransformer(nn.Module):
    """
    Full model:
      TemporalEmbedding → 4x TransformerBlock → LayerNorm → Linear head
    
    Input:  tokens [B, T], hours [B, T], days [B, T]
    Output: logits [B, T, VOCAB_SIZE]
    
    logits[b, t, :] = the model's probability distribution
    over the next sensor token at position t, for sequence b.
    """
    def __init__(self):
        super().__init__()
        self.embedding = TemporalEmbedding()
        self.blocks    = nn.ModuleList(
            [TransformerBlock() for _ in range(N_LAYERS)]
        )
        self.norm      = nn.LayerNorm(D_MODEL)
        self.head      = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)

    def forward(self, tokens, hours, days):
        x = self.embedding(tokens, hours, days)
        for block in self.blocks:
            x = block(x)
        x      = self.norm(x)
        logits = self.head(x)
        return logits


if __name__ == "__main__":
    model = SensorTransformer()
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters : {total:,}")

    # Smoke test — does it run?
    B, T = 4, 63
    tokens = torch.randint(1, VOCAB_SIZE, (B, T))  # avoid padding token 0
    hours  = torch.randint(0, N_HOURS,    (B, T))
    days   = torch.randint(0, N_DAYS,     (B, T))
    logits = model(tokens, hours, days)
    print(f"Output shape     : {logits.shape}")
    # Expected: torch.Size([4, 63, 26])