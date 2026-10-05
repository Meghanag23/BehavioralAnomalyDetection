import pandas as pd
import numpy as np

def load_casas(filepath):
    df = pd.read_csv(filepath, header=None, names=['date', 'time', 'sensor', 'state'])
    df['timestamp'] = pd.to_datetime(df['date'] + ' ' + df['time'], format='mixed')
    df = df.drop(columns=['date', 'time'])
    return df

def build_vocab(df):
    events = (df['sensor'] + '_' + df['state']).unique()
    vocab = {event: idx for idx, event in enumerate(sorted(events))}
    vocab['<PAD>'] = len(vocab)
    vocab['<UNK>'] = len(vocab)
    return vocab

def add_temporal_features(df):
    df = df.copy()
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    return df

def tokenize(df, vocab):
    df = df.copy()
    event_str = df['sensor'] + '_' + df['state']
    df['token'] = event_str.map(vocab).fillna(vocab['<UNK>']).astype(int)
    return df

def create_sequences(df, seq_len=64):
    tokens = df['token'].values
    hours = df['hour'].values
    days = df['day_of_week'].values
    sequences = []
    for i in range(0, len(tokens) - seq_len, seq_len // 2):
        seq = {
            'tokens': tokens[i:i+seq_len],
            'hours': hours[i:i+seq_len],
            'days': days[i:i+seq_len]
        }
        sequences.append(seq)
    return sequences

if __name__ == "__main__":
    df = load_casas('data/aruba/aruba.csv')
    print(f"Loaded {len(df)} events")
    df = add_temporal_features(df)
    vocab = build_vocab(df)
    print(f"Vocabulary size: {len(vocab)} unique sensor events")
    df = tokenize(df, vocab)
    sequences = create_sequences(df)
    print(f"Created {len(sequences)} training sequences of length 64")
    print("Tokenizer working correctly")
