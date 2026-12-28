# src/baseline_models.py
# Official baseline evaluation for RQ1 — Isolation Forest + One-Class SVM
# on Aruba, Milan and Cairo, under ONE controlled protocol.
#
# WHY THIS SCRIPT EXISTS
# ----------------------
# The earlier baseline numbers (src/baselines.py: IF F1=0.3186, OC-SVM F1=0.2901) were exploratory,
# Aruba only.  For RQ1 the transformer and the baselines must be scored on the SAME
# held-out windows with the SAME injected anomalies and the SAME threshold rule.
# This script defines that protocol, runs both baselines on every household you have
# downloaded, logs to MLflow, and SAVES the exact test sets so the transformer can be
# scored on identical windows later (see "NEXT STEP" at the bottom).
#
# PROTOCOL (all households identical)
# -----------------------------------
#   windows   : W=64, stride=32, chronological (same pipeline as Sprints 3-5)
#   split     : first ~72% train | gap | ~8% validation | gap | last 20% test
#               (a gap of W/stride windows is dropped at each boundary so no raw
#               event appears on both sides of a split)
#   training  : normal windows only, no labels, no injection
#   val/test  : NON-overlapping windows; each window is used once, either as normal
#               or as exactly one anomaly type; target prevalence 30% anomalous
#               (10% per type), same as the RQ1 proof of concept
#   injection : the project's OWN three functions from src/anomaly_injection.py
#               (inactive-time event, skipped transition, missing contextual event),
#               called unchanged; a window is kept as an anomaly only if the call really
#               changed its tokens or hours, so every "anomaly" label is a genuinely altered window
#   threshold : chosen on the VALIDATION set (max F1), applied unchanged to test
#   seeds     : models are trained once; the injection is redrawn for N_SEEDS seeds
#               and results are reported as mean +/- std over those test sets
#
# HOW TO RUN (from the project root, same as your other scripts)
# --------------------------------------------------------------
#   pip3 install scikit-learn pandas numpy mlflow      # mlflow is optional
#   python3 src/baseline_models.py                   # every household whose CSV exists
#   python3 src/baseline_models.py --households aruba milan
#   python3 src/baseline_models.py --no-mlflow
#   mlflow ui --backend-store-uri sqlite:///mlflow.db  # then open http://127.0.0.1:5000
#
# Expected files:  data/aruba/aruba.csv   data/milan/milan.csv   data/cairo/cairo.csv
# Missing files are skipped with a message; the script never crashes on a missing CSV.

import os
import sys
import json
import time
import pickle
import argparse
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'src')

# anomaly_injection.py calls random.seed(42) when first imported. Import it here, before any
# household runs, so that import cannot reseed a validation set midway (otherwise the first
# household's F1 depends on run order).
import anomaly_injection  # noqa: E402,F401

# ── Settings ──────────────────────────────────────────────────────────────────
HOUSEHOLD_CSV = {
    'aruba': os.path.join('data', 'aruba', 'aruba.csv'),
    'milan': os.path.join('data', 'milan', 'milan.csv'),
    'cairo': os.path.join('data', 'cairo', 'cairo.csv'),
}
W, STRIDE        = 64, 32
TEST_FRAC        = 0.20      # last 20% of windows = test
VAL_FRAC         = 0.10      # last 10% of the remaining windows = validation
ANOMALY_FRAC     = 0.30      # 30% of eval windows anomalous, 10% per type
N_SEEDS          = 5         # number of independently injected test sets
BASE_SEED        = 42
OCSVM_MAX_TRAIN  = 10_000    # One-Class SVM is O(n^2); cap the training windows
OCSVM_NU         = 0.10
IF_TREES         = 200
FEATURE_SETS     = ['bot', 'bot_time', 'bot_time_bigram']
MODELS           = ['isolation_forest', 'one_class_svm']
QUIET_HOURS      = [1, 2, 3, 4]   # same list anomaly_injection.py uses for Type 1
OUT_DIR          = 'results'
PROC_DIR         = os.path.join('data', 'processed')

FEATURE_DESC = {
    'bot':             'bag of tokens (token counts) — the Sprint 2 style baseline; blind to order and time',
    'bot_time':        'bag of tokens split into four 6-hour periods — adds time of day, still blind to order',
    'bot_time_bigram': 'bot_time + adjacent-token pair counts — adds local order (strongest classical baseline)',
}


# ══════════════════════════════════════════════════════════════════════════════
# 1. LOAD — uses exactly the same tokenizer.py pipeline as Sprints 3-5
# ══════════════════════════════════════════════════════════════════════════════

def load_household(csv_path):
    """Run the project's own pipeline and return windows as numpy arrays."""
    from tokenizer import (load_casas, build_vocab, add_temporal_features,
                           tokenize, create_sequences)
    df = load_casas(csv_path)
    n_events = len(df)
    df = add_temporal_features(df)
    vocab = build_vocab(df)                      # dict: token string -> id, incl. <PAD>, <UNK>
    df = tokenize(df, vocab)
    seqs = create_sequences(df, seq_len=W, stride=STRIDE)
    return {
        'tokens': np.array([s['tokens'] for s in seqs], dtype=np.int16),
        'hours':  np.array([s['hours']  for s in seqs], dtype=np.int8),
        'days':   np.array([s['days']   for s in seqs], dtype=np.int8),
        'vocab':  vocab,
        'n_events': n_events,
    }


def vocab_info(vocab):
    """Token-id facts needed later (PAD id, UNK id, total ids)."""
    pad, unk = vocab['<PAD>'], vocab['<UNK>']
    return {'pad': pad, 'unk': unk, 'V': max(vocab.values()) + 1, 'n_real': len(vocab) - 2}


# ══════════════════════════════════════════════════════════════════════════════
# 2. ANOMALY INJECTION — the project's own functions in src/anomaly_injection.py
# ══════════════════════════════════════════════════════════════════════════════
# Type 1  inactive_time      : hour of ONE position forced to 1-4 AM (tokens unchanged)
# Type 2  skipped_transition : a block of 3-5 tokens overwritten by the token after the block
# Type 3  missing_context    : 2-3 occurrences of the window's most common token -> <UNK>
# These are called exactly as in the RQ1 proof of concept.  A window is kept as an anomaly
# only if the call really changed its tokens or hours (e.g. Type 3 needs >=3 occurrences).

def inject(typ, tok, hrs, day, vocab_size):
    import anomaly_injection as AI
    seq = {'tokens': tok, 'hours': hrs, 'days': day}
    if typ == 1:
        out = AI.inject_inactive_time_event(seq, QUIET_HOURS)
    elif typ == 2:
        out = AI.inject_skipped_transition(seq)
    else:
        out = AI.inject_missing_contextual_event(seq, vocab_size)
    return np.asarray(out['tokens']), np.asarray(out['hours'])


def build_eval_set(T, H, D, info, rng, py_seed):
    """Turn a pool of held-out windows into a labelled evaluation set."""
    import random
    random.seed(py_seed)                          # anomaly_injection.py uses Python's global random
    N = len(T)
    per_type = int(round(ANOMALY_FRAC / 3 * N))
    taken = np.zeros(N, bool)
    chosen = {1: [], 2: [], 3: []}
    for typ in (3, 1, 2):                         # most restrictive type first
        for i in rng.permutation(np.where(~taken)[0]):
            if len(chosen[typ]) >= per_type:
                break
            t2, h2 = inject(typ, T[i], H[i], D[i], info['V'])
            if (t2 != T[i]).any() or (h2 != H[i]).any():
                chosen[typ].append((int(i), t2, h2))
                taken[i] = True
    n_anom = sum(len(v) for v in chosen.values())
    if n_anom == 0:
        raise RuntimeError('no window could be altered by any anomaly type')
    pool = np.where(~taken)[0]
    n_norm = min(int(round(n_anom * (1 - ANOMALY_FRAC) / ANOMALY_FRAC)), len(pool))
    norm_idx = rng.choice(pool, n_norm, replace=False)

    toks, hrs, dys, labels, types, src = [], [], [], [], [], []
    for i in norm_idx:
        toks.append(T[i]); hrs.append(H[i]); dys.append(D[i]); labels.append(0); types.append(0); src.append(i)
    for typ, items in chosen.items():
        for i, t2, h2 in items:
            toks.append(t2); hrs.append(h2); dys.append(D[i]); labels.append(1); types.append(typ); src.append(i)
    order = rng.permutation(len(labels))        # shuffle so order carries no information
    arr = lambda x, dt: np.array(x, dtype=dt)[order]
    return {'tokens': arr(toks, np.int16), 'hours': arr(hrs, np.int8), 'days': arr(dys, np.int8),
            'labels': arr(labels, np.int8), 'types': arr(types, np.int8), 'src_window_idx': arr(src, np.int64),
            'counts': {'normal': int(n_norm), 'type1': len(chosen[1]), 'type2': len(chosen[2]), 'type3': len(chosen[3])}}


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURES — three classical feature sets, all computed from a window alone
# ══════════════════════════════════════════════════════════════════════════════

def featurize(T, H, info, kind, chunk=4000):
    V, pad = info['V'], info['pad']
    out = []
    for a in range(0, len(T), chunk):
        t = T[a:a + chunk].astype(np.int64)
        h = H[a:a + chunk].astype(np.int64)
        n = len(t)
        rows = np.arange(n)[:, None]
        valid = t != pad
        feats = [np.bincount((rows * V + t)[valid], minlength=n * V).reshape(n, V)]
        if kind in ('bot_time', 'bot_time_bigram'):
            per = np.clip(h // 6, 0, 3)
            feats.append(np.bincount(((rows * 4 + per) * V + t)[valid], minlength=n * 4 * V).reshape(n, 4 * V))
        if kind == 'bot_time_bigram':
            v2 = valid[:, :-1] & valid[:, 1:]
            idx = ((rows * V + t[:, :-1]) * V + t[:, 1:])[v2]
            feats.append(np.bincount(idx, minlength=n * V * V).reshape(n, V * V))
        out.append(np.hstack(feats).astype(np.float32))
    return np.vstack(out)


# ══════════════════════════════════════════════════════════════════════════════
# 4. MODELS + METRICS
# ══════════════════════════════════════════════════════════════════════════════

def fit_scorer(model_name, Xtr, seed):
    """Fit on normal windows only; return a function X -> anomaly score (higher = more anomalous)."""
    if model_name == 'isolation_forest':
        m = IsolationForest(n_estimators=IF_TREES, contamination='auto', random_state=seed, n_jobs=-1).fit(Xtr)
        return lambda X: -m.score_samples(X), len(Xtr)
    rng = np.random.default_rng(seed)
    if len(Xtr) > OCSVM_MAX_TRAIN:
        Xtr = Xtr[rng.choice(len(Xtr), OCSVM_MAX_TRAIN, replace=False)]
    sc = StandardScaler().fit(Xtr)
    m = OneClassSVM(kernel='rbf', gamma='scale', nu=OCSVM_NU).fit(sc.transform(Xtr))
    return lambda X: -m.score_samples(sc.transform(X)), len(Xtr)


def best_f1_threshold(scores, labels):
    best_f1, best_t = -1.0, float(np.median(scores))
    for t in np.unique(np.percentile(scores, np.linspace(1, 99, 197))):
        pred = scores >= t
        tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum()); fn = int((~pred & (labels == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def evaluate(scores, labels, types, threshold):
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum()); fn = int((~pred & (labels == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    prev = float(labels.mean())
    res = {'auc': float(roc_auc_score(labels, scores)), 'ap': float(average_precision_score(labels, scores)),
           'f1': f1, 'precision': prec, 'recall': rec,
           'flag_all_f1': 2 * prev / (1 + prev), 'prevalence': prev}
    for k in (1, 2, 3):
        m = (types == 0) | (types == k)
        res[f'auc_type{k}'] = float(roc_auc_score(labels[m] > 0, scores[m])) if (types == k).any() else float('nan')
    return res


def mean_std(rows):
    out = {}
    for k in rows[0].keys():
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = (float(np.nanmean(v)), float(np.nanstd(v))) if np.isfinite(v).any() else (float('nan'), float('nan'))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 5. ONE HOUSEHOLD
# ══════════════════════════════════════════════════════════════════════════════

def run_household(name, csv_path, n_seeds):
    print('\n' + '=' * 66)
    print(f'  HOUSEHOLD: {name.upper()}   ({csv_path})')
    print('=' * 66)
    t0 = time.time()
    data = load_household(csv_path)
    T, H, D, vocab = data['tokens'], data['hours'], data['days'], data['vocab']
    info = vocab_info(vocab)
    n = len(T)
    print(f"  events={data['n_events']:,}  windows={n:,}  vocab={len(vocab)} (incl. <PAD>, <UNK>)")

    gap = int(np.ceil(W / STRIDE))
    n_test = int(TEST_FRAC * n)
    test_lo = n - n_test
    trainval_hi = test_lo - gap
    val_lo = int((1 - VAL_FRAC) * trainval_hi)
    train_hi = val_lo - gap
    step = max(1, W // STRIDE)                      # take every step-th window => no overlap
    train = np.arange(0, train_hi)
    val_pool = np.arange(val_lo, trainval_hi)[::step]
    test_pool = np.arange(test_lo, n)[::step]
    print(f'  split: train={len(train):,}  val pool={len(val_pool):,}  test pool={len(test_pool):,} (non-overlapping)')

    val_set = build_eval_set(T[val_pool], H[val_pool], D[val_pool], info, np.random.default_rng(BASE_SEED + 999), BASE_SEED + 999)
    test_sets = {}
    for s in range(n_seeds):
        test_sets[BASE_SEED + s] = build_eval_set(T[test_pool], H[test_pool], D[test_pool], info,
                                                  np.random.default_rng(BASE_SEED + s), BASE_SEED + s)
    c0 = test_sets[BASE_SEED]
    print(f"  test set (seed {BASE_SEED}): {c0['counts']}  prevalence={c0['labels'].mean():.2f}")
    for k in ('type1', 'type2', 'type3'):
        if c0['counts'][k] < 30:
            print(f"  WARNING: only {c0['counts'][k]} {k} anomalies in the test set -> per-type AUC for {k} is unreliable or n/a.")
    if int(c0['labels'].sum()) < 100:
        print(f"  WARNING: only {int(c0['labels'].sum())} anomalous test windows; AUC/F1 will be very noisy on this household.")

    results = []
    for feat in FEATURE_SETS:
        Xtr = featurize(T[train], H[train], info, feat)
        Xval = featurize(val_set['tokens'], val_set['hours'], info, feat)
        Xte = {s: featurize(ts['tokens'], ts['hours'], info, feat) for s, ts in test_sets.items()}
        for model in MODELS:
            t1 = time.time()
            scorer, n_fit = fit_scorer(model, Xtr, BASE_SEED)
            thr = best_f1_threshold(scorer(Xval), val_set['labels'])
            per_seed = [evaluate(scorer(Xte[s]), ts['labels'], ts['types'], thr) for s, ts in test_sets.items()]
            agg = mean_std(per_seed)
            print(f"  {model:<17} {feat:<16} AUC={agg['auc'][0]:.4f}±{agg['auc'][1]:.4f}  "
                  f"F1={agg['f1'][0]:.4f} (flag-all {agg['flag_all_f1'][0]:.4f})  "
                  f"[fit on {n_fit:,}, {time.time() - t1:.0f}s]")
            results.append({'household': name, 'model': model, 'features': feat, 'n_train_fit': n_fit,
                            'threshold': thr, 'metrics': agg, 'per_seed': per_seed})

    os.makedirs(PROC_DIR, exist_ok=True)
    with open(os.path.join(PROC_DIR, f'baseline_testsets_{name}.pkl'), 'wb') as f:
        pickle.dump({'household': name, 'W': W, 'stride': STRIDE, 'vocab': vocab,
                     'val_set': val_set, 'test_sets': test_sets,
                     'split': {'n_windows': n, 'train': [0, int(train_hi)], 'val_pool_start': int(val_lo), 'test_pool_start': int(test_lo)}}, f)
    meta = {'household': name, 'n_events': data['n_events'], 'n_windows': n, 'vocab_size': len(vocab),
            'n_train': int(len(train)),
            'test_counts': c0['counts'], 'seconds': round(time.time() - t0)}
    return meta, results


# ══════════════════════════════════════════════════════════════════════════════
# 6. MLFLOW + REPORT
# ══════════════════════════════════════════════════════════════════════════════

def log_mlflow(all_results, metas):
    try:
        import mlflow
    except ImportError:
        print('\n  mlflow not installed -> skipping MLflow (run: pip3 install mlflow). Results JSON/MD are still written.')
        return False
    # SQLite store: newer MLflow versions refuse the old ./mlruns file store.
    try:
        mlflow.set_tracking_uri('sqlite:///' + os.path.abspath('mlflow.db'))
        mlflow.set_experiment('baseline_models')
        for r in all_results:
            with mlflow.start_run(run_name=f"{r['household']}-{r['model']}-{r['features']}"):
                mlflow.log_params({'household': r['household'], 'model': r['model'], 'features': r['features'],
                                   'window': W, 'stride': STRIDE, 'n_seeds': len(r['per_seed']),
                                   'anomaly_frac': ANOMALY_FRAC, 'n_train_fit': r['n_train_fit'],
                                   'threshold_rule': 'max F1 on validation', 'base_seed': BASE_SEED})
                for k, (m, sd) in r['metrics'].items():
                    if np.isfinite(m):
                        mlflow.log_metric(k, m)
                        mlflow.log_metric(k + '_std', sd)
                mlflow.log_artifact(os.path.join(OUT_DIR, 'baseline_results.json'))
    except Exception as e:                       # logging must never lose the results already written
        print(f'\n  MLflow logging failed ({type(e).__name__}: {e}). Results JSON/MD are already saved.')
        return False
    print(f"\n  MLflow: logged {len(all_results)} runs to ./mlflow.db  (view with: mlflow ui --backend-store-uri sqlite:///mlflow.db)")
    return True


def write_report(all_results, metas, path):
    f = lambda t: 'n/a' if not np.isfinite(t[0]) else f'{t[0]:.3f} ± {t[1]:.3f}'
    L = ['# Baseline results (Isolation Forest, One-Class SVM)', '',
         f'Protocol: W={W}, stride={STRIDE}, chronological split, validation-calibrated threshold, '
         f'{ANOMALY_FRAC:.0%} anomalous eval windows (10% per type), mean ± std over {len(all_results[0]["per_seed"])} injected test sets.', '',
         '**Read AUC and AP first.** F1 depends on a threshold and on prevalence; "flag-all F1" is the F1 of a classifier that '
         'flags every window, so an F1 at or below it is not evidence of detection.', '']
    for meta in metas:
        h = meta['household']
        L += [f"## {h.capitalize()}", '',
              f"{meta['n_events']:,} events → {meta['n_windows']:,} windows, vocab {meta['vocab_size']}. "
              f"Test set: {meta['test_counts']}.", '',
              '| Model | Features | AUC | AP | F1 | Flag-all F1 | Precision | Recall | AUC inactive_time | AUC skipped_transition | AUC missing_context |',
              '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in [x for x in all_results if x['household'] == h]:
            m = r['metrics']
            L.append(f"| {r['model']} | {r['features']} | {f(m['auc'])} | {f(m['ap'])} | {f(m['f1'])} | {m['flag_all_f1'][0]:.3f} | "
                     f"{f(m['precision'])} | {f(m['recall'])} | {f(m['auc_type1'])} | {f(m['auc_type2'])} | {f(m['auc_type3'])} |")
        L.append('')
    L += ['## How to read the per-type columns', '',
          '- inactive_time changes only the HOUR of one position, never a token. `bot` has no time information, so it cannot see this type; '
          'the time-aware sets can only see it when the changed hour moves into a different 6-hour period.',
          '- missing_context writes the <UNK> token, which never occurs in normal training windows. A bag-of-tokens model can '
          'therefore detect it from the <UNK> count alone; a high AUC on this type reflects that property of the injection.', '']
    L += ['## Feature sets', ''] + [f'- `{k}` — {v}' for k, v in FEATURE_DESC.items()]
    L += ['', f'Hyper-parameters (fixed, not tuned on test): IsolationForest n_estimators={IF_TREES}; '
          f'OneClassSVM rbf, gamma=scale, nu={OCSVM_NU}, trained on at most {OCSVM_MAX_TRAIN:,} windows after standardisation.', '']
    with open(path, 'w') as fh:
        fh.write('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--households', nargs='+', default=list(HOUSEHOLD_CSV))
    ap.add_argument('--seeds', type=int, default=N_SEEDS)
    ap.add_argument('--no-mlflow', action='store_true')
    args = ap.parse_args()

    all_results, metas = [], []
    for name in args.households:
        path = HOUSEHOLD_CSV[name]
        if not os.path.exists(path):
            print(f'\n  [{name}] {path} not found -> skipped.  Download it from the CASAS page and place it there.')
            continue
        try:
            meta, res = run_household(name, path, args.seeds)
        except Exception as e:
            print(f'\n  [{name}] FAILED: {type(e).__name__}: {e}')
            continue
        metas.append(meta); all_results += res

    if not all_results:
        print('\n  Nothing ran. Check the CSV paths above.')
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, 'baseline_results.json'), 'w') as fh:
        json.dump({'meta': metas, 'results': all_results,
                   'protocol': {'W': W, 'stride': STRIDE, 'anomaly_frac': ANOMALY_FRAC, 'seeds': args.seeds,
                                'ocsvm_nu': OCSVM_NU, 'ocsvm_max_train': OCSVM_MAX_TRAIN, 'if_trees': IF_TREES}}, fh, indent=2)
    write_report(all_results, metas, os.path.join(OUT_DIR, 'baseline_report.md'))
    if not args.no_mlflow:
        log_mlflow(all_results, metas)
    print(f"\n  Wrote {OUT_DIR}/baseline_results.json and {OUT_DIR}/baseline_report.md")
    print(f"  Test sets saved to {PROC_DIR}/baseline_testsets_<household>.pkl")
    print('  NEXT STEP: score the transformer on those saved test sets (same windows, same labels) for the RQ1 comparison.')


if __name__ == '__main__':
    main()
