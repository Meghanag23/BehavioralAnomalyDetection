import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


def load_casas(filepath):
    # CASAS files have no column headers, so we name them ourselves
    df = pd.read_csv(filepath, header=None, names=['date', 'time', 'sensor', 'state'])
    
    # Merge date and time into one column so we can do time math later
    df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='mixed')
    
    # Don't need these separately anymore
    df = df.drop(columns=['date', 'time'])
    return df


def build_vocab(df):
    # Combine sensor + state to get strings like "M001_ON", "D003_OPEN"
    events = (df['sensor'] + '_' + df['state']).unique()
    
    # Sort so the IDs are consistent every time we run this
    vocab = {event: idx for idx, event in enumerate(sorted(events))}
    
    # <PAD> for fixed-length batching, <UNK> for events not seen during training
    vocab['<PAD>'] = len(vocab)
    vocab['<UNK>'] = len(vocab)
    return vocab


def add_temporal_features(df):
    df = df.copy()
    
    # What hour of the day did this event happen?
    df['hour'] = df['timestamp'].dt.hour
    
    # What day of the week? (0 = Monday, 6 = Sunday)
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    return df


def tokenize(df, vocab):
    df = df.copy()
    
    # Build the "M001_ON" style string for each row
    event_str = df['sensor'] + '_' + df['state']
    
    # Look up each event in the vocab; anything missing becomes <UNK>
    df['token'] = event_str.map(vocab).fillna(vocab['<UNK>']).astype(int)
    return df


def create_sequences(df, seq_len=64, stride=32):
    tokens = df['token'].values
    hours  = df['hour'].values
    days   = df['day_of_week'].values

    sequences = []
    for i in range(0, len(tokens) - seq_len, stride):
        # Grab a 64-token chunk along with its time features
        sequences.append({
            'tokens': tokens[i : i + seq_len],
            'hours':  hours[i : i + seq_len],
            'days':   days[i : i + seq_len]
        })
    return sequences


class CASASDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]

        tokens = torch.tensor(seq['tokens'], dtype=torch.long)
        hours  = torch.tensor(seq['hours'],  dtype=torch.long)
        days   = torch.tensor(seq['days'],   dtype=torch.long)

        # Shift by one: model sees tokens 0-62, tries to predict tokens 1-63
        return {
            'input_ids': tokens[:-1],
            'hours':     hours[:-1],
            'days':      days[:-1],
            'labels':    tokens[1:]
        }


if __name__ == "__main__":
    
    df = load_casas('data/aruba/aruba.csv')
    print(f"Loaded {len(df)} events")

    df = add_temporal_features(df)

    vocab = build_vocab(df)
    print(f"Vocabulary size: {len(vocab)} unique sensor events")

    df = tokenize(df, vocab)

    sequences = create_sequences(df, seq_len=64, stride=32)
    print(f"Created {len(sequences)} sequences of length 64")

    dataset    = CASASDataset(sequences)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    # Quick sanity check — pull one batch and print the shapes
    batch = next(iter(dataloader))
    print(f"\nDataLoader verification:")
    print(f"  input_ids : {batch['input_ids'].shape}")  # expect [32, 63]
    print(f"  labels    : {batch['labels'].shape}")      # expect [32, 63]
    print(f"  hours     : {batch['hours'].shape}")       # expect [32, 63]
    print(f"  days      : {batch['days'].shape}")        # expect [32, 63]
    print(f"  dtype     : {batch['input_ids'].dtype}")   # expect torch.int64
    print(f"  sample    : {batch['input_ids'][0][:10]}")
    print("\nDataLoader working correctly")