# src/ablation_window_size.py
# Sprint 4: Window size ablation — W=128, 256, 512 vs locked W=64 baseline
# Trains a fresh transformer for each window size; saves results to data/processed/

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pickle
import numpy as np
import os
import random
from sklearn.metrics import f1_score, roc_auc_score, precision_score, recall_score

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {DEVICE}")

# ── Architecture constants (identical to Sprint 3) ───────────────────────────
VOCAB_SIZE = 26
N_HOURS    = 24
N_DAYS     = 7
D_MODEL    = 128
N_HEADS    = 4
N_LAYERS   = 4
D_FF       = 512
DROPOUT    = 0.1
PAD_TOKEN  = 0
EPOCHS     = 10
LR         = 1e-4


# ── Model (mirrors transformer_model.py exactly) ─────────────────────────────

class TemporalEmbedding(nn.Module):
    """
    Combines four learned embeddings:
      1. token_embed  — which sensor event (0-25)
      2. hour_embed   — hour of day (0-23)
      3. day_embed    — day of week (0-6)
      4. pos_embed    — position in sequence (0 to W-1)
    All four are summed.
    """
    def __init__(self, max_seq_len):
        super().__init__()
        self.token_embed = nn.Embedding(VOCAB_SIZE,  D_MODEL, padding_idx=PAD_TOKEN)
        self.hour_embed  = nn.Embedding(N_HOURS,     D_MODEL)
        self.day_embed   = nn.Embedding(N_DAYS,      D_MODEL)
        self.pos_embed   = nn.Embedding(max_seq_len, D_MODEL)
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
    One transformer block:
      - Multi-head self-attention with causal mask
      - Add & Norm
      - Feed-forward (Linear → GELU → Linear)
      - Add & Norm
    Causal mask enforces that position i can only attend to positions 0..i-1.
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
        T    = x.size(1)
        mask = torch.triu(
            torch.ones(T, T, device=x.device), diagonal=1
        ).bool()
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x


class SensorTransformer(nn.Module):
    """
    TemporalEmbedding → 4x TransformerBlock → LayerNorm → Linear head
    Input:  tokens [B, T], hours [B, T], days [B, T]
    Output: logits [B, T, VOCAB_SIZE]
    """
    def __init__(self, max_seq_len):
        super().__init__()
        self.embedding = TemporalEmbedding(max_seq_len)
        self.blocks    = nn.ModuleList(
            [TransformerBlock() for _ in range(N_LAYERS)]
        )
        self.norm = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)

    def forward(self, tokens, hours, days):
        x      = self.embedding(tokens, hours, days)
        for block in self.blocks:
            x  = block(x)
        x      = self.norm(x)
        logits = self.head(x)
        return logits


# ── Dataset ──────────────────────────────────────────────────────────────────

class AblationDataset(Dataset):
    """
    Wraps normal training sequences for a given window size W.
    Returns input tokens[0:W-1], target tokens[1:W].
    """
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq    = self.sequences[idx]
        tokens = torch.tensor(seq['tokens'], dtype=torch.long)
        hours  = torch.tensor(seq['hours'],  dtype=torch.long)
        days   = torch.tensor(seq['days'],   dtype=torch.long)
        # Input = first W-1 tokens; Target = last W-1 tokens (shifted by 1)
        return tokens[:-1], hours[:-1], days[:-1], tokens[1:]


# ── Anomaly injection (mirrors anomaly_injection.py) ─────────────────────────

def inject_type1(tokens, hours, days):
    """Contextual anomaly: sleep-window activity (1-4 AM)."""
    t = list(tokens)
    for i in range(len(t)):
        if 1 <= hours[i] <= 4:
            t[i] = random.randint(11, 25)  # kitchen/active-room sensors
    return t

def inject_type2(tokens, hours, days):
    """Collective anomaly: reversed sub-sequence (broken routine order)."""
    t  = list(tokens)
    n  = len(t)
    ss = n // 3
    sl = max(3, n // 4)
    sub = t[ss:ss+sl]
    sub.reverse()
    t[ss:ss+sl] = sub
    return t

def inject_type3(tokens, hours, days):
    """Collective anomaly: missing door/contextual event (door tokens removed)."""
    t = list(tokens)
    for i in range(len(t)):
        if t[i] in range(19, 26):   # door-range tokens
            t[i] = PAD_TOKEN
    return t


# ── Sequence builder for ablation ────────────────────────────────────────────

def build_sequences_from_real_data(seq_len, stride):
    """
    Loads the real CASAS Aruba data via the same pipeline as train.py,
    then creates windows of the requested size.
    Returns all windows (tokens, hours, days) as list of dicts.
    """
    import sys
    sys.path.insert(0, 'src')
    from tokenizer import load_casas, build_vocab, add_temporal_features, tokenize, create_sequences

    df  = load_casas('data/aruba/aruba.csv')
    df  = add_temporal_features(df)
    vocab = build_vocab(df)
    df  = tokenize(df, vocab)
    sequences = create_sequences(df, seq_len=seq_len, stride=stride)
    return sequences


# ── Perplexity scoring ───────────────────────────────────────────────────────

def compute_perplexity(model, tokens, hours, days, criterion):
    """Score one sequence (mirrors perplexity_scorer.py)."""
    model.eval()
    with torch.no_grad():
        t   = torch.tensor(tokens[:-1], dtype=torch.long).unsqueeze(0).to(DEVICE)
        h   = torch.tensor(hours[:-1],  dtype=torch.long).unsqueeze(0).to(DEVICE)
        d   = torch.tensor(days[:-1],   dtype=torch.long).unsqueeze(0).to(DEVICE)
        tgt = torch.tensor(tokens[1:],  dtype=torch.long).unsqueeze(0).to(DEVICE)
        logits = model(t, h, d)
        loss   = criterion(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
        return torch.exp(loss).item()


# ── Single ablation run ──────────────────────────────────────────────────────

def run_ablation(W, batch_size_train=32, batch_size_eval=16):
    """
    Train a fresh transformer on window size W, score the test set,
    calibrate threshold, and return metrics dict.
    """
    stride = W // 2

    print("\n" + "="*55)
    print(f"  ABLATION  W={W}  stride={stride}")
    print("="*55)

    # ── Load real CASAS data ──────────────────────────────────────
    print("Loading CASAS Aruba sequences...")
    sequences = build_sequences_from_real_data(seq_len=W, stride=stride)
    n_total   = len(sequences)
    n_train   = int(0.8 * n_total)
    print(f"Total windows: {n_total}  Train: {n_train}  Test pool: {n_total - n_train}")

    # ── Training ──────────────────────────────────────────────────
    train_seqs = sequences[:n_train]
    dataset    = AblationDataset(train_seqs)
    loader     = DataLoader(dataset, batch_size=batch_size_train, shuffle=True, num_workers=0)

    model     = SensorTransformer(max_seq_len=W).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)

    best_loss = float('inf')
    os.makedirs('data/processed', exist_ok=True)

    print("Training...")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for tokens, hours, days, targets in loader:
            tokens  = tokens.to(DEVICE)
            hours   = hours.to(DEVICE)
            days    = days.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            logits = model(tokens, hours, days)
            loss   = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"  Epoch {epoch+1}/{EPOCHS}  Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), f'data/processed/ablation_model_W{W}.pt')
            print(f"    → Saved best model (loss={best_loss:.4f})")

    print(f"Training complete. Best loss: {best_loss:.4f}")

    # ── Build test set (inject anomalies into pool) ───────────────
    pool_seqs = sequences[n_train:]
    n_pool    = len(pool_seqs)
    n_per     = max(10, n_pool // 4)   # ~1000 per type like Sprint 3

    test_items = []
    # Normal
    for i in range(n_per * 3):
        seq = pool_seqs[i % n_pool]
        test_items.append({'tokens': seq['tokens'], 'hours': seq['hours'],
                           'days': seq['days'], 'label': 0})
    # Anomalous — one-third each type
    for inject_fn in [inject_type1, inject_type2, inject_type3]:
        for i in range(n_per):
            seq = pool_seqs[i % n_pool]
            t   = inject_fn(seq['tokens'], seq['hours'], seq['days'])
            test_items.append({'tokens': t, 'hours': seq['hours'],
                               'days': seq['days'], 'label': 1})

    n_normal   = sum(1 for x in test_items if x['label'] == 0)
    n_anomaly  = sum(1 for x in test_items if x['label'] == 1)
    print(f"Test set: {len(test_items)} sequences ({n_normal} normal, {n_anomaly} anomalous)")

    # ── Score test set ────────────────────────────────────────────
    print("Scoring test sequences...")
    criterion_eval = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN, reduction='mean')
    scores = []
    labels = []
    for item in test_items:
        pp = compute_perplexity(
            model, item['tokens'], item['hours'], item['days'], criterion_eval
        )
        scores.append(pp)
        labels.append(item['label'])

    scores = np.array(scores)
    labels = np.array(labels)

    # ── Drop NaN/Inf scores (can occur when all tokens are PAD after injection) ──
    valid  = np.isfinite(scores)
    if not valid.all():
        print(f"  Warning: dropping {(~valid).sum()} NaN/Inf scores before evaluation")
    scores = scores[valid]
    labels = labels[valid]

    # ── Save perplexity scores ────────────────────────────────────
    pkl_path = f'data/processed/perplexity_scores_W{W}.pkl'
    with open(pkl_path, 'wb') as f:
        pickle.dump({'scores': scores, 'labels': labels, 'W': W}, f)
    print(f"Scores saved to {pkl_path}")

    # ── Threshold calibration (mirrors evaluate.py exactly) ──────
    cal_size    = len(scores) // 10
    cal_scores  = scores[:cal_size]
    cal_labels  = labels[:cal_size]
    eval_scores = scores[cal_size:]
    eval_labels = labels[cal_size:]

    best_f1     = 0
    best_thresh = np.percentile(scores, 70)
    for pct in range(50, 90):
        thresh = np.percentile(cal_scores, pct)
        preds  = (cal_scores >= thresh).astype(int)
        f1     = f1_score(cal_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1     = f1
            best_thresh = thresh

    # ── Evaluate on remaining 90% ─────────────────────────────────
    y_pred = (eval_scores >= best_thresh).astype(int)
    y_true = eval_labels

    ablation_f1  = f1_score(y_true, y_pred)
    ablation_auc = roc_auc_score(y_true, eval_scores)
    ablation_p   = precision_score(y_true, y_pred)
    ablation_r   = recall_score(y_true, y_pred)

    pp_normal   = scores[labels == 0].mean()
    pp_anomaly  = scores[labels == 1].mean()
    pp_ratio    = pp_anomaly / pp_normal

    print(f"\nW={W} Results:")
    print(f"  F1        : {ablation_f1:.4f}")
    print(f"  AUC       : {ablation_auc:.4f}")
    print(f"  Precision : {ablation_p:.4f}")
    print(f"  Recall    : {ablation_r:.4f}")
    print(f"  Threshold : {best_thresh:.4f}")
    print(f"  PP normal : {pp_normal:.2f}  anomaly: {pp_anomaly:.2f}  ratio: {pp_ratio:.2f}x")

    return {
        'W':            W,
        'stride':       stride,
        'n_windows':    n_total,
        'best_loss':    float(best_loss),
        'f1':           float(ablation_f1),
        'auc':          float(ablation_auc),
        'precision':    float(ablation_p),
        'recall':       float(ablation_r),
        'threshold':    float(best_thresh),
        'pp_normal':    float(pp_normal),
        'pp_anomaly':   float(pp_anomaly),
        'pp_ratio':     float(pp_ratio),
    }


# ── Print final comparison table ─────────────────────────────────────────────

def print_ablation_results(results):
    print("\n" + "="*55)
    print("SPRINT 4 RESULTS — Window Size Ablation")
    print("="*55)
    print(f"{'W':>6}  {'F1':>8}  {'AUC':>8}  {'Precision':>10}  {'Recall':>8}")
    print("-"*55)

    # Locked Sprint 3 baseline
    print(f"{'64 (locked)':>10}  {'0.5565':>8}  {'0.7133':>8}  {'0.5687':>10}  {'0.5449':>8}")

    for W in [128, 256, 512]:
        if W in results:
            r = results[W]
            print(f"{W:>10}  {r['f1']:>8.4f}  {r['auc']:>8.4f}  {r['precision']:>10.4f}  {r['recall']:>8.4f}")

    print("="*55)
    print("\nNote: W=64 is the locked Sprint 3 baseline (real CASAS Aruba data).")
    print("W=128/256/512 are ablation runs on the same real CASAS data.\n")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs('data/processed', exist_ok=True)

    results = {}

    # Adjust batch sizes to avoid OOM: larger W → shorter batch
    ablation_configs = [
        (128, 32, 16),   # W=128: standard batches
        (256, 16,  8),   # W=256: halved to handle 4x longer sequences
        (512,  8,  4),   # W=512: quartered for the same reason
    ]

    for (W, bs_train, bs_eval) in ablation_configs:
        results[W] = run_ablation(W, batch_size_train=bs_train, batch_size_eval=bs_eval)

    # Save combined results
    with open('data/processed/ablation_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("All ablation results saved to data/processed/ablation_results.pkl")

    print_ablation_results(results)
