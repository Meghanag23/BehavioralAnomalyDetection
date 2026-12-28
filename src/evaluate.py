import pickle
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

def evaluate_transformer():
    with open('data/processed/perplexity_scores.pkl', 'rb') as f:
        data = pickle.load(f)
    scores = data['scores']
    labels = data['labels']

    with open('data/processed/baseline_results.pkl', 'rb') as f:
        baseline_results = pickle.load(f)

    # Split: first 10% for threshold calibration, rest for evaluation
    cal_size    = len(scores) // 10
    cal_scores  = scores[:cal_size]
    cal_labels  = labels[:cal_size]
    eval_scores = scores[cal_size:]
    eval_labels = labels[cal_size:]

    # Find best threshold on calibration set
    best_f1     = 0
    best_thresh = np.percentile(scores, 70)
    for pct in range(50, 90):
        thresh = np.percentile(cal_scores, pct)
        preds  = (cal_scores >= thresh).astype(int)
        f1     = f1_score(cal_labels, preds, zero_division=0)
        if f1 > best_f1:
            best_f1     = f1
            best_thresh = thresh

    # Evaluate on remaining 90%
    y_pred = (eval_scores >= best_thresh).astype(int)
    y_true = eval_labels

    transformer_f1  = f1_score(y_true, y_pred)
    transformer_auc = roc_auc_score(y_true, eval_scores)
    transformer_p   = precision_score(y_true, y_pred)
    transformer_r   = recall_score(y_true, y_pred)

    print("\n" + "="*55)
    print("RQ1 RESULTS — Transformer vs Baselines")
    print("="*55)
    print(f"{'Model':<25} {'F1':>8} {'AUC':>8}")
    print("-"*55)
    for b in baseline_results:
        print(f"{b['model']:<25} {b['f1']:>8.4f} {b['auc']:>8.4f}")
    print(f"{'Transformer':<25} {transformer_f1:>8.4f} {transformer_auc:>8.4f}")
    print("="*55)
    print(f"\nTransformer Precision : {transformer_p:.4f}")
    print(f"Transformer Recall    : {transformer_r:.4f}")
    print(f"Threshold used        : {best_thresh:.4f}")

if __name__ == "__main__":
    evaluate_transformer()