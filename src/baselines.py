import pickle
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from tokenizer import load_casas, build_vocab, add_temporal_features, tokenize, create_sequences

random_state = 42

# ── Feature extraction ────────────────────────────────────────────────────────
def extract_features(sequence, vocab_size=26):
    tokens = np.array(sequence['tokens'])
    hours  = np.array(sequence['hours'])
    days   = np.array(sequence['days'])

    token_counts = np.bincount(tokens, minlength=vocab_size)  # 26 features
    hour_counts  = np.bincount(hours,  minlength=24)           # 24 features
    day_counts   = np.bincount(days,   minlength=7)            #  7 features
    unique_count = len(np.unique(tokens))                      #  1 feature
    most_common  = int(np.argmax(token_counts))                #  1 feature

    return np.concatenate([token_counts, hour_counts,
                        day_counts, [unique_count, most_common]])  # 59 features

# ── Load data ─────────────────────────────────────────────────────────────────
def load_data():
    df = load_casas('data/aruba/aruba.csv')
    df = add_temporal_features(df)
    vocab = build_vocab(df)
    df = tokenize(df, vocab)
    sequences = create_sequences(df, seq_len=64, stride=32)
    return sequences

# ── Build train/test split ────────────────────────────────────────────────────
def build_splits(sequences):
    with open('data/processed/test_indices.pkl', 'rb') as f:
        test_indices = pickle.load(f)

    with open('data/processed/test_set.pkl', 'rb') as f:
        test_set = pickle.load(f)

    test_index_set = set(test_indices)
    train_sequences = [sequences[i] for i in range(len(sequences))
                    if i not in test_index_set]

    X_train = np.array([extract_features(s) for s in train_sequences])

    X_test  = np.array([extract_features(item['sequence']) for item in test_set])
    y_test  = np.array([item['label'] for item in test_set])

    print(f"Training sequences : {len(X_train)}")
    print(f"Test sequences     : {len(X_test)}")
    print(f"Test labels        : {sum(y_test)} anomalies, {len(y_test)-sum(y_test)} normal")

    return X_train, X_test, y_test

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(name, y_test, y_pred, y_scores):
    precision = precision_score(y_test, y_pred)
    recall    = recall_score(y_test, y_pred)
    f1        = f1_score(y_test, y_pred)
    auc       = roc_auc_score(y_test, y_scores)
    print(f"\n{name}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    return {'model': name, 'precision': precision,
            'recall': recall, 'f1': f1, 'auc': auc}

# ── Train and evaluate Isolation Forest ──────────────────────────────────────
def run_isolation_forest(X_train, X_test, y_test):
    print("\nTraining Isolation Forest...")
    model = IsolationForest(n_estimators=100, contamination=0.30,
                            random_state=random_state)
    model.fit(X_train)
    raw   = model.predict(X_test)       # -1 = anomaly, 1 = normal
    y_pred   = np.where(raw == -1, 1, 0)
    y_scores = -model.score_samples(X_test)  # higher = more anomalous
    return evaluate("Isolation Forest", y_test, y_pred, y_scores)

# ── Train and evaluate One-Class SVM ─────────────────────────────────────────
def run_one_class_svm(X_train, X_test, y_test):
    print("\nTraining One-Class SVM...")
    model = OneClassSVM(kernel='rbf', nu=0.30)
    model.fit(X_train)
    raw      = model.predict(X_test)    # -1 = anomaly, 1 = normal
    y_pred   = np.where(raw == -1, 1, 0)
    y_scores = -model.decision_function(X_test)
    return evaluate("One-Class SVM", y_test, y_pred, y_scores)

# ── Save results ──────────────────────────────────────────────────────────────
def save_results(results):
    with open('data/processed/baseline_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nBaseline results saved to data/processed/baseline_results.pkl")

# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sequences = load_data()
    X_train, X_test, y_test = build_splits(sequences)

    results = []
    results.append(run_isolation_forest(X_train, X_test, y_test))
    results.append(run_one_class_svm(X_train, X_test, y_test))

    print("\n" + "="*55)
    print("  Baseline Results Summary")
    print("="*55)
    for r in results:
        print(f"  {r['model']:<25} F1={r['f1']:.4f}  AUC={r['auc']:.4f}")
    print("="*55)

    save_results(results)