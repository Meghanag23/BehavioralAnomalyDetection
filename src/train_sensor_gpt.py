# src/train_sensor_gpt.py
"""
S8: train SensorGPT per household and score perplexity PP(W).

Proposal S8 task: "Train transformer on all CASAS sequences per household;
perplexity scoring PP(W); loss curves logged in MLflow".

WHAT IS REUSED FROM S6 (so the S9 comparison is like-for-like)
  * windows          : baseline_models.load_household (same tokenizer pipeline, W=64, stride=32)
  * training windows : windows [0, split.train[1]) of the chronological order, normal only,
                       exactly the span the baselines were fitted on
  * validation set   : val_set saved in data/processed/baseline_testsets_<household>.pkl
  * test sets        : the 5 saved injected test sets (seeds 42-46), same windows, same labels
  * threshold rule   : maximum F1 on the validation set, applied unchanged to test
  * metrics          : baseline_models.evaluate / mean_std (AUC, AP, precision, recall, F1,
                       flag-all F1, per-type AUC)

WHAT IS NEW
  * the model is trained on normal training windows only; the validation set's NORMAL windows
    give the loss used for early stopping (anomalous validation windows are never used for
    training or early stopping; they are used only to pick the F1 threshold, as in S6)
  * score = window perplexity PP(W) = exp(mean next-token NLL), higher = more anomalous
  * per-epoch train/validation loss is logged to MLflow (sqlite:///mlflow_s8.db, experiment
    "transformer_s8"); the locked S6 database mlflow.db is NOT touched

Training settings (AdamW, warmup + cosine decay, batch 64, grad-clip 1.0, early stopping) are
this script's choices, not values taken from the proposal.

RUN (from the repository root, venv active)
  python src/train_sensor_gpt.py --smoke                       # 1 short epoch, prints time estimate
  python src/train_sensor_gpt.py --households cairo --presets poc
  python src/train_sensor_gpt.py                               # all households, both presets
  mlflow ui --backend-store-uri sqlite:///mlflow_s8.db
"""
import argparse
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, 'src')
import baseline_models as BM                      # S6 protocol: windows, threshold rule, metrics
from sensor_gpt import SensorGPT, make_config, lm_loss, window_perplexity, count_parameters

BATCH_SIZE   = 64
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 200
GRAD_CLIP    = 1.0
SEED         = 42
LR_BY_PRESET = {'poc': 1e-3, 'plan': 3e-4}
MLFLOW_URI   = 'sqlite:///' + os.path.abspath('mlflow_s8.db')
MLFLOW_EXP   = 'transformer_s8'
OUT_DIR      = 'results'
CKPT_DIR     = BM.PROC_DIR


def pick_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def to_t(a):
    return torch.from_numpy(np.asarray(a, dtype=np.int64))


# ── data ──────────────────────────────────────────────────────────────────────

def load_household_split(household):
    """Windows + the S6 saved split/val/test sets for one household."""
    data = BM.load_household(BM.HOUSEHOLD_CSV[household])
    pkl = os.path.join(BM.PROC_DIR, f'baseline_testsets_{household}.pkl')
    with open(pkl, 'rb') as f:
        saved = pickle.load(f)
    n = len(data['tokens'])
    if saved['vocab'] != data['vocab']:
        raise RuntimeError(f'{household}: vocabulary differs from the one saved by S6')
    if saved['split']['n_windows'] != n:
        raise RuntimeError(f"{household}: {n} windows now vs {saved['split']['n_windows']} saved by S6")
    train_hi = saved['split']['train'][1]
    return data, saved, train_hi


# ── scoring ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def mean_loss(model, tok, hr, dy, pad_id, device, bs=256):
    model.eval()
    total, n = 0.0, 0
    for i in range(0, len(tok), bs):
        t, h, d = tok[i:i + bs].to(device), hr[i:i + bs].to(device), dy[i:i + bs].to(device)
        loss = lm_loss(model(t[:, :-1], h[:, :-1], d[:, :-1]), t[:, 1:], pad_id)
        total += loss.item() * len(t)
        n += len(t)
    return total / n


@torch.no_grad()
def score_windows(model, tok, hr, dy, pad_id, device, bs=256):
    """PP(W) for each window: input = first 63 events, target = events 2..64."""
    model.eval()
    out = []
    for i in range(0, len(tok), bs):
        t, h, d = tok[i:i + bs].to(device), hr[i:i + bs].to(device), dy[i:i + bs].to(device)
        pp = window_perplexity(model(t[:, :-1], h[:, :-1], d[:, :-1]), t[:, 1:], pad_id)
        out.append(pp.cpu())
    return torch.cat(out).numpy()


# ── MLflow (never allowed to stop a training run) ─────────────────────────────

class Tracker:
    def __init__(self, enabled, run_name, params):
        self.mlflow = None
        if not enabled:
            return
        try:
            import mlflow
            mlflow.set_tracking_uri(MLFLOW_URI)
            mlflow.set_experiment(MLFLOW_EXP)
            mlflow.start_run(run_name=run_name)
            mlflow.log_params(params)
            self.mlflow = mlflow
        except Exception as e:
            print(f'  MLflow disabled for this run ({type(e).__name__}: {e})')

    def metric(self, key, value, step=None):
        if self.mlflow is not None and value is not None and math.isfinite(value):
            try:
                self.mlflow.log_metric(key, float(value), step=step)
            except Exception:
                pass

    def artifact(self, path):
        if self.mlflow is not None:
            try:
                self.mlflow.log_artifact(path)
            except Exception:
                pass

    def end(self):
        if self.mlflow is not None:
            try:
                self.mlflow.end_run()
            except Exception:
                pass


# ── one (household, preset) run ───────────────────────────────────────────────

def train_one(household, preset, args, device):
    print('\n' + '=' * 70)
    print(f'  {household.upper()}  preset={preset}  device={device}')
    print('=' * 70)
    t_start = time.time()
    data, saved, train_hi = load_household_split(household)
    info = BM.vocab_info(data['vocab'])
    pad_id, vocab_size = info['pad'], info['V']

    tr_tok, tr_hr, tr_dy = (to_t(data[k][:train_hi]) for k in ('tokens', 'hours', 'days'))
    n_train_full = len(tr_tok)
    if args.max_train_windows:
        tr_tok, tr_hr, tr_dy = tr_tok[:args.max_train_windows], tr_hr[:args.max_train_windows], tr_dy[:args.max_train_windows]
    n_train = len(tr_tok)

    val = saved['val_set']
    normal = val['labels'] == 0
    vn_tok, vn_hr, vn_dy = (to_t(val[k][normal]) for k in ('tokens', 'hours', 'days'))
    print(f'  vocab={vocab_size} (pad id {pad_id})  train windows={n_train:,}  '
          f'validation normal windows={len(vn_tok):,}')

    torch.manual_seed(SEED)
    cfg = make_config(vocab_size, pad_id, preset)
    model = SensorGPT(cfg).to(device)
    n_params = count_parameters(model)
    lr = LR_BY_PRESET[preset]
    print(f'  parameters={n_params:,}  lr={lr}  batch={BATCH_SIZE}  max epochs={args.epochs}  patience={args.patience}')

    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': WEIGHT_DECAY},
                             {'params': no_decay, 'weight_decay': 0.0}], lr=lr, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(n_train / BATCH_SIZE)
    total_steps = steps_per_epoch * args.epochs

    def lr_at(step):
        if step < WARMUP_STEPS:
            return lr * (step + 1) / WARMUP_STEPS
        prog = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))

    params = {'household': household, 'preset': preset, 'd_model': cfg.d_model, 'n_layers': cfg.n_layers,
              'n_heads': cfg.n_heads, 'd_ff': cfg.d_ff, 'dropout': cfg.dropout, 'n_params': n_params,
              'lr': lr, 'batch_size': BATCH_SIZE, 'weight_decay': WEIGHT_DECAY, 'warmup_steps': WARMUP_STEPS,
              'max_epochs': args.epochs, 'patience': args.patience, 'n_train_windows': n_train,
              'window': BM.W, 'stride': BM.STRIDE, 'seed': SEED, 'device': str(device),
              'threshold_rule': 'max F1 on validation'}
    tracker = Tracker(not args.no_mlflow and not args.smoke, f'{household}-{preset}', params)

    history, best_val, best_state, bad, step = [], float('inf'), None, 0, 0
    g = torch.Generator().manual_seed(SEED)
    t_train = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.time()
        perm = torch.randperm(n_train, generator=g)
        run_loss, seen = 0.0, 0
        for i in range(0, n_train, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            t, h, d = tr_tok[idx].to(device), tr_hr[idx].to(device), tr_dy[idx].to(device)
            for grp in opt.param_groups:
                grp['lr'] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            loss = lm_loss(model(t[:, :-1], h[:, :-1], d[:, :-1]), t[:, 1:], pad_id)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            run_loss += loss.item() * len(idx)
            seen += len(idx)
            step += 1
        tr_loss = run_loss / seen
        va_loss = mean_loss(model, vn_tok, vn_hr, vn_dy, pad_id, device)
        history.append({'epoch': epoch, 'train_loss': tr_loss, 'val_loss': va_loss,
                        'val_ppl': math.exp(va_loss), 'seconds': round(time.time() - t_ep, 1)})
        tracker.metric('train_loss', tr_loss, epoch)
        tracker.metric('val_loss', va_loss, epoch)
        tracker.metric('val_perplexity', math.exp(va_loss), epoch)
        flag = ''
        if va_loss < best_val - 1e-4:
            best_val, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = '  <- best'
        else:
            bad += 1
        print(f'  epoch {epoch:2d}/{args.epochs}  train {tr_loss:.4f}  val {va_loss:.4f} '
              f'(ppl {math.exp(va_loss):.3f})  {time.time() - t_ep:.0f}s{flag}')
        if bad >= args.patience:
            print(f'  early stop: validation loss has not improved for {args.patience} epochs')
            break

    train_secs = time.time() - t_train
    if args.smoke:
        est = train_secs / len(history) * (n_train_full / n_train)
        print(f'\n  SMOKE: {train_secs:.1f}s for {n_train} windows -> estimated '
              f'{est / 60:.1f} min per full epoch on {device} for {household}/{preset}')
        print('  SMOKE finished; nothing saved.')
        return None

    model.load_state_dict(best_state)
    os.makedirs(CKPT_DIR, exist_ok=True)
    ckpt = os.path.join(CKPT_DIR, f'sensor_gpt_{household}_{preset}.pt')
    torch.save({'state_dict': best_state, 'config': cfg.__dict__}, ckpt)

    # ── score validation + 5 test sets with PP(W); S6 threshold rule and metrics ──
    def score(ts):
        return score_windows(model, to_t(ts['tokens']), to_t(ts['hours']), to_t(ts['days']), pad_id, device)

    thr = BM.best_f1_threshold(score(val), val['labels'])
    per_seed = []
    for seed, ts in saved['test_sets'].items():
        sc = score(ts)
        r = BM.evaluate(sc, ts['labels'], ts['types'], thr)
        r['ppl_normal_mean'] = float(sc[ts['labels'] == 0].mean())
        r['ppl_anomalous_mean'] = float(sc[ts['labels'] == 1].mean())
        per_seed.append(r)
    agg = BM.mean_std(per_seed)

    for k, (m, sd) in agg.items():
        tracker.metric('test_' + k, m)
        tracker.metric('test_' + k + '_std', sd)
    tracker.metric('best_val_loss', best_val)
    tracker.metric('epochs_run', len(history))

    result = {'household': household, 'preset': preset, 'n_params': n_params, 'params': params,
              'best_val_loss': best_val, 'epochs_run': len(history), 'threshold': thr,
              'metrics': agg, 'per_seed': per_seed, 'history': history, 'checkpoint': ckpt,
              'train_seconds': round(train_secs), 'total_seconds': round(time.time() - t_start)}
    os.makedirs(OUT_DIR, exist_ok=True)
    out_json = os.path.join(OUT_DIR, f'transformer_{household}_{preset}.json')
    with open(out_json, 'w') as fh:
        json.dump(result, fh, indent=2)
    tracker.artifact(out_json)
    tracker.end()

    f = lambda k: f'{agg[k][0] * 100:.1f}'
    print(f"\n  RESULT {household}/{preset}: AUC {f('auc')}%  precision {f('precision')}%  recall {f('recall')}%  "
          f"F1 {f('f1')}% (flag-all {f('flag_all_f1')}%)")
    print(f"  per-type AUC  inactive-time {f('auc_type1')}%  skipped {f('auc_type2')}%  missing-context {f('auc_type3')}%")
    print(f"  mean PP(W): normal {agg['ppl_normal_mean'][0]:.3f}  anomalous {agg['ppl_anomalous_mean'][0]:.3f}")
    print(f'  saved {out_json} and {ckpt}')
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--households', nargs='+', default=list(BM.HOUSEHOLD_CSV))
    ap.add_argument('--presets', nargs='+', default=['poc', 'plan'], choices=['poc', 'plan'])
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--max-train-windows', type=int, default=0)
    ap.add_argument('--no-mlflow', action='store_true')
    ap.add_argument('--smoke', action='store_true',
                    help='one short epoch on a small subset; prints a time estimate; saves nothing')
    args = ap.parse_args()
    if args.smoke:
        args.epochs, args.patience = 1, 1
        args.max_train_windows = args.max_train_windows or 2000
        if args.households == list(BM.HOUSEHOLD_CSV):
            args.households = ['cairo']
        if args.presets == ['poc', 'plan']:
            args.presets = ['poc', 'plan']      # time both so you can plan the full run

    device = pick_device()
    print(f'Device: {device}   torch {torch.__version__}')
    results = []
    for hh in args.households:
        if not os.path.exists(BM.HOUSEHOLD_CSV[hh]):
            print(f'  [{hh}] CSV not found -> skipped')
            continue
        for preset in args.presets:
            r = train_one(hh, preset, args, device)
            if r:
                results.append(r)
    if results:
        # rebuild the combined file from every per-run file, so separate invocations accumulate
        import glob
        allruns = []
        for path in sorted(glob.glob(os.path.join(OUT_DIR, 'transformer_*_*.json'))):
            with open(path) as fh:
                allruns.append(json.load(fh))
        with open(os.path.join(OUT_DIR, 'transformer_results.json'), 'w') as fh:
            json.dump(allruns, fh, indent=2)
        print(f'\n  Wrote {OUT_DIR}/transformer_results.json ({len(allruns)} runs in total)')


if __name__ == '__main__':
    main()
