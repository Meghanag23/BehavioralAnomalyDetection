import torch
import torch.nn as nn
import pickle
import numpy as np
from transformer_model import SensorTransformer, VOCAB_SIZE

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def compute_perplexity(model, tokens, hours, days, criterion):
    model.eval()
    with torch.no_grad():
        t   = torch.tensor(tokens[:-1], dtype=torch.long).unsqueeze(0).to(DEVICE)
        h   = torch.tensor(hours[:-1],  dtype=torch.long).unsqueeze(0).to(DEVICE)
        d   = torch.tensor(days[:-1],   dtype=torch.long).unsqueeze(0).to(DEVICE)
        tgt = torch.tensor(tokens[1:],  dtype=torch.long).unsqueeze(0).to(DEVICE)
        logits = model(t, h, d)
        loss   = criterion(logits.reshape(-1, VOCAB_SIZE), tgt.reshape(-1))
        perplexity = torch.exp(loss).item()
    return perplexity

def score_test_set():
    model = SensorTransformer().to(DEVICE)
    model.load_state_dict(
        torch.load('data/processed/best_model.pt', map_location=DEVICE)
    )
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='mean')

    with open('data/processed/test_set.pkl', 'rb') as f:
        test_set = pickle.load(f)

    scores = []
    labels = []

    for item in test_set:
        seq = item['sequence']
        pp  = compute_perplexity(
            model, seq['tokens'], seq['hours'], seq['days'], criterion
        )
        scores.append(pp)
        labels.append(item['label'])

    scores = np.array(scores)
    labels = np.array(labels)

    with open('data/processed/perplexity_scores.pkl', 'wb') as f:
        pickle.dump({'scores': scores, 'labels': labels}, f)

    print(f"Scored {len(scores)} test sequences")
    print(f"Normal sequences    — mean perplexity: {scores[labels==0].mean():.2f}")
    print(f"Anomalous sequences — mean perplexity: {scores[labels==1].mean():.2f}")
    print(f"Separation ratio: {scores[labels==1].mean() / scores[labels==0].mean():.2f}x")

if __name__ == "__main__":
    score_test_set()