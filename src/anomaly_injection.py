import pandas as pd
import numpy as np
import random
import pickle
import os
from tokenizer import load_casas, build_vocab, add_temporal_features, tokenize, create_sequences

random.seed(42)
np.random.seed(42)

def inject_inactive_time_event(sequence, quiet_hours):
    seq = {
        'tokens': sequence['tokens'].copy(),
        'hours':  sequence['hours'].copy(),
        'days':   sequence['days'].copy()
    }
    
    # pick a random position in the middle to inject
    # avoid first and last 5 positions so context still looks normal around it
    inject_pos = random.randint(5, len(seq['tokens']) - 5)
    
    # force the hour at that position to a quiet hour from real data
    seq['hours'][inject_pos] = random.choice(quiet_hours)
    
    return seq

def inject_skipped_transition(sequence):
    seq = {
        'tokens': sequence['tokens'].copy(),
        'hours':  sequence['hours'].copy(),
        'days':   sequence['days'].copy()
    }
    
    # pick a random block of 3 to 5 consecutive positions in the middle
    block_size = random.randint(3, 5)
    start_pos  = random.randint(5, len(seq['tokens']) - block_size - 5)
    end_pos    = start_pos + block_size
    
    # remove those positions by jumping over them
    # replace the block with the token that comes after it
    # this simulates skipping intermediate steps in a routine
    for pos in range(start_pos, end_pos):
        seq['tokens'][pos] = seq['tokens'][end_pos]
        seq['hours'][pos]  = seq['hours'][end_pos]
        seq['days'][pos]   = seq['days'][end_pos]
    
    return seq

def inject_missing_contextual_event(sequence, vocab_size):
    seq = {
        'tokens': sequence['tokens'].copy(),
        'hours':  sequence['hours'].copy(),
        'days':   sequence['days'].copy()
    }
    
    # find the most common token in this sequence — this is the "expected" event
    tokens = seq['tokens']
    unique, counts = np.unique(tokens, return_counts=True)
    most_common_token = unique[np.argmax(counts)]
    
    # find all positions where this common token appears
    positions = np.where(tokens == most_common_token)[0]
    
    # if it appears enough times, remove some occurrences
    if len(positions) >= 3:
        # randomly remove 2 to 3 of its occurrences
        remove_count = random.randint(2, 3)
        remove_positions = random.sample(list(positions), remove_count)
        
        # replace with UNK token — the event is now absent
        unk_id = vocab_size - 1  # UNK is the last token in vocab
        for pos in remove_positions:
            seq['tokens'][pos] = unk_id
    
    return seq

def create_test_set(sequences, quiet_hours, vocab_size, test_ratio=0.20):
    # take 20% of sequences as the test set
    n_test = int(len(sequences) * test_ratio)
    test_indices = sorted(random.sample(range(len(sequences)), n_test))
    test_sequences = [sequences[i] for i in test_indices]
    
    # split test set into 3 equal groups — one per anomaly type
    quarter = len(test_sequences) // 10   # 10% each
    normal_seqs = test_sequences[:quarter*7]      # 70%
    type1_seqs  = test_sequences[quarter*7:quarter*8]   # 10%
    type2_seqs  = test_sequences[quarter*8:quarter*9]   # 10%
    type3_seqs  = test_sequences[quarter*9:]             # 10%

    labeled_data = []

    # normal sequences — label 0
    for seq in normal_seqs:
        labeled_data.append({'sequence': seq, 'label': 0, 'type': 'normal'})

    # type 1 — inactive time event — label 1
    for seq in type1_seqs:
        injected = inject_inactive_time_event(seq, quiet_hours)
        labeled_data.append({'sequence': injected, 'label': 1, 'type': 'inactive_time'})

    # type 2 — skipped transition — label 1
    for seq in type2_seqs:
        injected = inject_skipped_transition(seq)
        labeled_data.append({'sequence': injected, 'label': 1, 'type': 'skipped_transition'})

    # type 3 — missing contextual event — label 1
    for seq in type3_seqs:
        injected = inject_missing_contextual_event(seq, vocab_size)
        labeled_data.append({'sequence': injected, 'label': 1, 'type': 'missing_context'})
    # count results
    normal_count   = sum(1 for d in labeled_data if d['label'] == 0)
    anomaly_count  = sum(1 for d in labeled_data if d['label'] == 1)

    print("=" * 55)
    print("  Test Set Created")
    print("=" * 55)
    print(f"  Total sequences     : {len(labeled_data)}")
    print(f"  Normal  (label=0)   : {normal_count}")
    print(f"  Anomaly (label=1)   : {anomaly_count}")
    print(f"  Type 1 inactive_time     : {sum(1 for d in labeled_data if d['type']=='inactive_time')}")
    print(f"  Type 2 skipped_transition: {sum(1 for d in labeled_data if d['type']=='skipped_transition')}")
    print(f"  Type 3 missing_context   : {sum(1 for d in labeled_data if d['type']=='missing_context')}")
    print("=" * 55)

    return labeled_data, test_indices


if __name__ == "__main__":
    df = load_casas('data/aruba/aruba.csv')
    df = add_temporal_features(df)
    vocab = build_vocab(df)
    df = tokenize(df, vocab)
    sequences = create_sequences(df, seq_len=64, stride=32)

    quiet_hours = [1, 2, 3, 4]
    vocab_size  = len(vocab)

    test_set, test_indices = create_test_set(sequences, quiet_hours, vocab_size)

    print(f"\nSample normal sequence label   : {test_set[0]['label']}")
    print(f"Sample anomaly sequence label  : {test_set[7008]['label']}")
    print(f"Sample anomaly type            : {test_set[7008]['type']}")
    os.makedirs('data/processed', exist_ok=True)
    with open('data/processed/test_set.pkl', 'wb') as f:
        pickle.dump(test_set, f)
    print("Test set saved to data/processed/test_set.pkl")
    with open('data/processed/test_indices.pkl', 'wb') as f:
        pickle.dump(test_indices, f)
    print("Test indices saved to data/processed/test_indices.pkl")