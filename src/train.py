# src/train.py
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pickle
import os
from tokenizer import load_casas, build_vocab, add_temporal_features, tokenize, create_sequences
from transformer_model import SensorTransformer, VOCAB_SIZE

BATCH_SIZE = 32
EPOCHS     = 10
LR         = 1e-4
SEQ_LEN    = 64
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Training on: {DEVICE}")


class SensorDataset(Dataset):
    """
    Wraps normal training sequences.
    Each item returns:
      input_tokens  — tokens[0:63]
      input_hours   — hours[0:63]
      input_days    — days[0:63]
      target_tokens — tokens[1:64]  (what the model must predict)
    """
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        seq = self.sequences[idx]
        tokens = torch.tensor(seq['tokens'], dtype=torch.long)
        hours  = torch.tensor(seq['hours'],  dtype=torch.long)
        days   = torch.tensor(seq['days'],   dtype=torch.long)
        # Input = first 63 tokens, Target = last 63 tokens (shifted by 1)
        return tokens[:-1], hours[:-1], days[:-1], tokens[1:]


def load_training_sequences():
    """
    Load all sequences EXCEPT the locked test indices.
    This guarantees no test data leaks into training.
    """
    df = load_casas('data/aruba/aruba.csv')
    df = add_temporal_features(df)
    vocab = build_vocab(df)
    df = tokenize(df, vocab)
    sequences = create_sequences(df, seq_len=SEQ_LEN, stride=32)

    with open('data/processed/test_indices.pkl', 'rb') as f:
        test_indices = pickle.load(f)

    test_index_set = set(test_indices)
    train_sequences = [
        sequences[i] for i in range(len(sequences))
        if i not in test_index_set
    ]
    print(f"Training sequences: {len(train_sequences)}")
    return train_sequences


def train():
    sequences = load_training_sequences()
    dataset   = SensorDataset(sequences)
    loader    = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model     = SensorTransformer().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # ignore PAD token

    best_loss = float('inf')
    os.makedirs('data/processed', exist_ok=True)

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch_idx, (tokens, hours, days, targets) in enumerate(loader):
            tokens  = tokens.to(DEVICE)
            hours   = hours.to(DEVICE)
            days    = days.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            logits = model(tokens, hours, days)
            # logits shape: [B, 63, 26]
            # targets shape: [B, 63]
            # CrossEntropyLoss expects [B*63, 26] and [B*63]
            loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                targets.reshape(-1)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(loader)
        print(f"Epoch {epoch+1}/{EPOCHS}  Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), 'data/processed/best_model.pt')
            print(f"  → Saved best model (loss={best_loss:.4f})")

    print(f"\nTraining complete. Best loss: {best_loss:.4f}")
    print("Model saved to data/processed/best_model.pt")


if __name__ == "__main__":
    train()