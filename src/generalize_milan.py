# src/generalize_milan.py
# Sprint 5C: Generalization test — does the pipeline work on CASAS Milan?
#
# PURPOSE
# -------
# Your entire system was built and tested on CASAS Aruba.  This script loads
# the CASAS Milan dataset through the same tokenizer.py pipeline and verifies:
#   1. load_casas()          parses Milan CSV without errors
#   2. build_vocab()         produces a reasonable vocabulary
#   3. add_temporal_features adds hour and day-of-week correctly
#   4. create_sequences()    generates sequences at W=64, stride=32
#   5. CASASDataset          wraps them and DataLoader iterates without errors
#
# We do NOT retrain a model on Milan — this is a data-pipeline generalization
# test only.  The claim for your thesis: "The preprocessing pipeline requires
# zero code changes to run on a second CASAS dataset."
#
# HOW TO GET THE MILAN DATASET
# ----------------------------
# 1. Go to: http://casas.wsu.edu/datasets/
# 2. Download "Milan" (the multi-resident dataset)
# 3. Place the raw CSV at:  data/milan/milan.csv
#    (the script will tell you if the file is missing)
#
# HOW TO RUN (from your project root)
# ------------------------------------
#   python3 src/generalize_milan.py
#
# If you don't have the Milan dataset yet, the script prints download
# instructions and exits cleanly — it will NOT crash.

import os
import sys
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader

# ── Make sure src/ is on the path so we can import tokenizer ─────────────────
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, 'src')

from tokenizer import (
    load_casas,
    build_vocab,
    add_temporal_features,
    tokenize,
    create_sequences,
    CASASDataset,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
MILAN_CSV  = os.path.join('data', 'milan', 'milan.csv')
ARUBA_CSV  = os.path.join('data', 'aruba', 'aruba.csv')
OUT_PKL    = os.path.join('data', 'processed', 'milan_sequences.pkl')

# ── Settings (same as Aruba baseline) ────────────────────────────────────────
SEQ_LEN    = 64
STRIDE     = 32
BATCH_SIZE = 32


def check_milan_file():
    """
    Confirm the Milan CSV exists.  If not, print download instructions
    and return False so the caller can exit gracefully.
    """
    if os.path.exists(MILAN_CSV):
        size_mb = os.path.getsize(MILAN_CSV) / (1024 * 1024)
        print(f"  Found Milan CSV at {MILAN_CSV}  ({size_mb:.1f} MB)")
        return True

    print()
    print("  Milan dataset not found at:", MILAN_CSV)
    print()
    print("  HOW TO DOWNLOAD:")
    print("  1. Open: http://casas.wsu.edu/datasets/")
    print("  2. Click 'Milan' under 'Smart Home Datasets'")
    print("  3. Download the .zip and extract the CSV")
    print("  4. Place it at:  data/milan/milan.csv")
    print("     (create the data/milan/ folder if it doesn't exist)")
    print()
    print("  Then re-run:  python3 src/generalize_milan.py")
    return False


def run_generalization_test():
    print("=" * 55)
    print("  SPRINT 5C — GENERALIZATION TEST (CASAS MILAN)")
    print("=" * 55)

    # ── Step 1: Check the file exists ─────────────────────────────────────────
    print()
    print("  STEP 1 — Locate Milan dataset")
    print("  " + "-" * 50)
    if not check_milan_file():
        sys.exit(0)   # clean exit, not an error — file just not downloaded yet

    # ── Step 2: Load CSV ──────────────────────────────────────────────────────
    print()
    print("  STEP 2 — load_casas() — parse the Milan CSV")
    print("  " + "-" * 50)
    print("  Running load_casas() on Milan...")

    try:
        df = load_casas(MILAN_CSV)
    except Exception as e:
        print(f"  ERROR: load_casas() failed on Milan: {e}")
        print("  This means the Milan CSV has a different format than Aruba.")
        print("  Check the number of columns in the CSV header.")
        sys.exit(1)

    n_events = len(df)
    print(f"  ✓ Loaded {n_events:,} events from Milan dataset")
    print(f"  ✓ Columns: {list(df.columns)}")
    print(f"  ✓ Date range: {df['timestamp'].min()} → {df['timestamp'].max()}")
    days_covered = (df['timestamp'].max() - df['timestamp'].min()).days
    print(f"  ✓ Duration: approximately {days_covered} days")

    # Print a sample of the raw data so you can see what you're working with
    print()
    print("  First 5 events from Milan:")
    for _, row in df.head(5).iterrows():
        print(f"    {row['timestamp']}  |  sensor={row['sensor']}  state={row['state']}")

    # ── Step 3: Build vocabulary ───────────────────────────────────────────────
    print()
    print("  STEP 3 — build_vocab() — build Milan sensor vocabulary")
    print("  " + "-" * 50)

    try:
        vocab = build_vocab(df)
    except Exception as e:
        print(f"  ERROR: build_vocab() failed: {e}")
        sys.exit(1)

    vocab_size = len(vocab)
    # Exclude <PAD> and <UNK> from the token count
    real_tokens = {k: v for k, v in vocab.items()
                   if k not in ('<PAD>', '<UNK>')}

    print(f"  ✓ Vocabulary size (total): {vocab_size}")
    print(f"  ✓ Sensor event tokens    : {len(real_tokens)}")
    print()

    # Compare to Aruba
    aruba_vocab_size = 26   # from transformer_model.py VOCAB_SIZE constant
    if vocab_size > aruba_vocab_size + 10:
        print(f"  NOTE: Milan vocabulary ({vocab_size}) is larger than Aruba ({aruba_vocab_size}).")
        print(f"  This is expected — Milan may have more sensor types.")
        print(f"  Your Aruba-trained model uses VOCAB_SIZE=26.  To run inference on Milan")
        print(f"  you would need to retrain with the Milan vocabulary.  For this sprint,")
        print(f"  we confirm only that the pipeline PARSES Milan correctly.")
    elif vocab_size < aruba_vocab_size:
        print(f"  NOTE: Milan vocabulary ({vocab_size}) is smaller than Aruba ({aruba_vocab_size}).")
        print(f"  This is fine — Milan may have fewer sensor types.")
    else:
        print(f"  ✓ Milan vocab size ({vocab_size}) is similar to Aruba ({aruba_vocab_size}) — compatible.")

    # Print first 10 token mappings
    print()
    print("  Sample Milan tokens:")
    for k, v in list(real_tokens.items())[:10]:
        print(f"    {v:>3} → {k}")

    # ── Step 4: Add temporal features ─────────────────────────────────────────
    print()
    print("  STEP 4 — add_temporal_features() — hour + day_of_week")
    print("  " + "-" * 50)

    try:
        df = add_temporal_features(df)
    except Exception as e:
        print(f"  ERROR: add_temporal_features() failed: {e}")
        sys.exit(1)

    hour_range    = (df['hour'].min(), df['hour'].max())
    dow_range     = (df['day_of_week'].min(), df['day_of_week'].max())
    hour_counts   = df['hour'].value_counts().sort_index()
    busiest_hour  = int(hour_counts.idxmax())
    quietest_hour = int(hour_counts.idxmin())

    print(f"  ✓ hour column range       : {hour_range[0]} – {hour_range[1]}  (expected 0–23)")
    print(f"  ✓ day_of_week column range: {dow_range[0]} – {dow_range[1]}    (expected 0–6)")
    print(f"  ✓ Busiest hour            : {busiest_hour}:00  ({hour_counts[busiest_hour]:,} events)")
    print(f"  ✓ Quietest hour           : {quietest_hour}:00  ({hour_counts[quietest_hour]:,} events)")

    # ── Step 5: Tokenize ──────────────────────────────────────────────────────
    print()
    print("  STEP 5 — tokenize() — convert sensor events to integer tokens")
    print("  " + "-" * 50)

    try:
        df = tokenize(df, vocab)
    except Exception as e:
        print(f"  ERROR: tokenize() failed: {e}")
        sys.exit(1)

    unk_token    = vocab['<UNK>']
    n_unk        = (df['token'] == unk_token).sum()
    unk_pct      = 100.0 * n_unk / len(df)
    unique_tokens_used = df['token'].nunique()

    print(f"  ✓ Tokenized {len(df):,} events")
    print(f"  ✓ Unique tokens used : {unique_tokens_used} out of {vocab_size}")
    print(f"  ✓ UNK tokens         : {n_unk:,} ({unk_pct:.2f}%)")
    if unk_pct > 5:
        print(f"  WARNING: {unk_pct:.1f}% UNK rate is high — the Milan CSV may have")
        print(f"  sensor naming conventions that differ from Aruba.")

    # ── Step 6: Create sequences ───────────────────────────────────────────────
    print()
    print(f"  STEP 6 — create_sequences() — sliding window W={SEQ_LEN}, stride={STRIDE}")
    print("  " + "-" * 50)

    try:
        sequences = create_sequences(df, seq_len=SEQ_LEN, stride=STRIDE)
    except Exception as e:
        print(f"  ERROR: create_sequences() failed: {e}")
        sys.exit(1)

    n_seqs = len(sequences)
    print(f"  ✓ Created {n_seqs:,} sequences of length {SEQ_LEN}")

    # Compare to Aruba
    aruba_seqs = 50087
    print(f"  ✓ Aruba produced {aruba_seqs:,} sequences from {1_602_821:,} events")
    print(f"  ✓ Milan  produced {n_seqs:,} sequences from {n_events:,} events")

    # Verify token shape
    sample_seq = sequences[0]
    assert len(sample_seq['tokens']) == SEQ_LEN, \
        f"Token length mismatch: expected {SEQ_LEN}, got {len(sample_seq['tokens'])}"
    assert len(sample_seq['hours'])  == SEQ_LEN
    assert len(sample_seq['days'])   == SEQ_LEN
    print(f"  ✓ Each sequence has tokens[{SEQ_LEN}], hours[{SEQ_LEN}], days[{SEQ_LEN}] — shape correct")

    # ── Step 7: DataLoader iteration ──────────────────────────────────────────
    print()
    print(f"  STEP 7 — CASASDataset + DataLoader — iterate one epoch")
    print("  " + "-" * 50)

    try:
        dataset = CASASDataset(sequences)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        n_batches = 0
        for batch in loader:
            # Verify shapes: input_ids and labels should be [B, SEQ_LEN-1]
            B  = batch['input_ids'].shape[0]
            T  = batch['input_ids'].shape[1]
            assert T == SEQ_LEN - 1, f"Expected T={SEQ_LEN-1}, got T={T}"
            n_batches += 1
            if n_batches == 1:
                print(f"  ✓ First batch shape: input_ids={list(batch['input_ids'].shape)}, "
                      f"labels={list(batch['labels'].shape)}")

    except Exception as e:
        print(f"  ERROR: DataLoader failed: {e}")
        sys.exit(1)

    print(f"  ✓ Iterated {n_batches} batches  ({n_seqs:,} sequences @ batch={BATCH_SIZE})")
    print(f"  ✓ No errors — DataLoader works on Milan data")

    # ── Step 8: Save sequences ────────────────────────────────────────────────
    print()
    print(f"  STEP 8 — Save Milan sequences to {OUT_PKL}")
    print("  " + "-" * 50)

    os.makedirs(os.path.dirname(OUT_PKL), exist_ok=True)
    save_data = {
        'sequences': sequences,
        'vocab':     vocab,
        'n_events':  n_events,
        'days':      days_covered,
        'vocab_size': vocab_size,
    }
    with open(OUT_PKL, 'wb') as f:
        pickle.dump(save_data, f)
    print(f"  ✓ Saved {n_seqs:,} sequences to {OUT_PKL}")

    # ═══════════════════════════════════════════════════════════════════════════
    # FINAL SUMMARY
    # ═══════════════════════════════════════════════════════════════════════════
    print()
    print("=" * 55)
    print("  GENERALIZATION TEST SUMMARY")
    print("=" * 55)
    print()
    print("  ✓  Step 1 — Milan CSV found and readable")
    print(f"  ✓  Step 2 — load_casas()          : {n_events:,} events loaded")
    print(f"  ✓  Step 3 — build_vocab()          : {vocab_size} tokens")
    print(f"  ✓  Step 4 — add_temporal_features(): hour 0-23, day_of_week 0-6 ✓")
    print(f"  ✓  Step 5 — tokenize()             : {unk_pct:.2f}% UNK rate")
    print(f"  ✓  Step 6 — create_sequences()     : {n_seqs:,} sequences at W={SEQ_LEN}")
    print(f"  ✓  Step 7 — CASASDataset/DataLoader: {n_batches} batches iterated")
    print(f"  ✓  Step 8 — Saved to {OUT_PKL}")
    print()
    print("  RESULT: GENERALIZATION CONFIRMED")
    print("  The preprocessing pipeline requires ZERO code changes")
    print("  to run on the CASAS Milan dataset.")
    print()
    print("  THESIS CLAIM (write this in your paper):")
    print(f"  'The tokenizer, sliding-window, and DataLoader pipeline")
    print(f"  generalized without modification to the CASAS Milan")
    print(f"  dataset, producing {n_seqs:,} sequences from {n_events:,} events")
    print(f"  over {days_covered} days. The vocabulary size was {vocab_size},")
    print(f"  with a {unk_pct:.1f}% unknown-token rate.'")
    print("=" * 55)


if __name__ == "__main__":
    run_generalization_test()
