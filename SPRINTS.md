# Sprint log (Autumn 2026)

A sprint by sprint record of what was built, which files hold it, and what came out of it. Dates come from the git history. Numbers come from the files in `results/`.

Setup used throughout: CASAS homes Aruba, Milan and Cairo. Each sensor reading becomes a token such as `Bedroom ON`. Windows hold 64 events and move forward by 32. The split is chronological (about 72% train, 8% validation, 20% test, with a gap of two windows between parts). Anomalies are injected into the validation and test sets, 30% of windows (10% per type), redrawn over five seeds (42 to 46).

## Sprint 1: Project setup and tokenizer (early October)
- Created the repo and read the CASAS Aruba file, which has no column headers (date, time, sensor, state).
- `src/tokenizer.py` merges sensor and state into one token, adds hour and day of week, builds the vocabulary and cuts the stream into windows.
- Fixed timestamp parsing so mixed date formats load correctly.
- `src/data_exploration.py` looks at events per hour and finds the quiet hours used later for anomaly injection.
- Commits: initial project structure and timestamp fix (Oct 4)

## Sprint 2: One household tokenized (October)
- Aruba tokenized end to end with W=64 and stride 32, wrapped in a PyTorch Dataset and DataLoader.
- `scripts/compute_windor.py` checks window statistics on the raw file.

## Sprint 3: Anomaly injection and proof of concept model (October)
- `src/anomaly_injection.py` builds a labeled test set with three anomaly types:
  - inactive time: the hour of one event is changed to 1 to 4 AM
  - skipped transition: a block of 3 to 5 events is replaced by the event after it
  - missing context: 2 to 3 copies of the most common token are replaced by the unknown token
- `src/transformer_model.py`, `src/train.py` and `src/perplexity_scorer.py` hold the first small transformer, its training loop and the perplexity score.
- `src/evaluate.py` and `src/baselines.py` hold the first comparison against Isolation Forest and One-Class SVM.
- Commits: anomaly injection module and saved test indices (Oct 25)
- Note: these early scripts use the first, random split and a vocabulary of 26. They are kept for history. The locked results come from Sprint 6 onward.

## Sprint 4: Proof of concept checks (late October to early November)
- `src/ablation_window_size.py` trains a fresh model at W=128, 256 and 512 and compares each with W=64.
- Longer windows scored lower, so W=64 was kept.

## Sprint 5: Anomaly validation, benchmark and a second home (November)
- 5A, `src/validate_injection.py`: draws 200 normal windows per type, injects, and checks that each anomaly really has the intended property.
- 5B, `src/benchmark_dataloader.py`: measures how fast the DataLoader produces batches at each window size.
- 5C, `src/generalize_milan.py`: pushes Milan through the same tokenizer and DataLoader to confirm the pipeline works on a second home. No model is retrained there.

## Sprint 6: Locked baselines (December 16)
- `src/baseline_models.py` rebuilds the protocol: chronological split, threshold chosen on validation only, five injected test sets, three feature sets (bag of tokens, plus time, plus bigrams).
- Isolation Forest uses 200 trees. One-Class SVM uses an RBF kernel, nu 0.1 and at most 10,000 training windows. Settings were fixed and not tuned on test data.
- Output: `results/baseline_results.json` and `results/baseline_report.md`. Locked before any transformer was trained.
- Best baseline AUC (One-Class SVM, bag of tokens): Aruba 0.638, Milan 0.617, Cairo 0.664. Isolation Forest stays near 0.50.

## Sprint 7: SensorGPT model (December 16)
- `src/sensor_gpt.py`: decoder only, GPT-2 style transformer. Input is the sum of token, hour, day of week and position embeddings. The output layer shares weights with the token embedding.
- Two presets:
  - `poc`: 4 layers, 128 dimensions, 4 heads, feed forward 512, 808,576 parameters (Aruba)
  - `plan`: 7 layers, 384 dimensions, 6 heads, feed forward 1536, 12,467,712 parameters (12,465,408 on Cairo)
- `tests/test_sensor_gpt.py`: 25 unit tests. Run `python -m pytest tests/test_sensor_gpt.py -v`.
- Tests pass with `python -m pytest tests/test_sensor_gpt.py -v`.

## Sprint 8: Training per home and perplexity scoring (December 16)
- `src/train_sensor_gpt.py` trains each preset on every home using normal training windows only. Early stopping uses the loss on normal validation windows. Anomalous validation windows only pick the F1 threshold.
- Score: window perplexity, higher means more unusual.
- Settings: AdamW, batch size 64, weight decay 0.1, 200 warmup steps, up to 20 epochs, patience 3.
- Loss curves are logged to MLflow in `mlflow_s8.db` (experiment `transformer_s8`).
- Output: `results/transformer_<home>_<preset>.json` and `results/transformer_results.json`.

## Sprint 9: Comparing the transformer with the baselines (December)
Mean over five seeds. AUC is the main metric.

| Home | Small transformer AUC | Large transformer AUC | Best baseline AUC |
|---|---|---|---|
| Aruba | 0.754 | 0.757 | 0.638 |
| Milan | 0.717 | 0.714 | 0.617 |
| Cairo | 0.795 | 0.798 | 0.664 |

AUC by anomaly type (small transformer):

| Home | Inactive time | Skipped transition | Missing context |
|---|---|---|---|
| Aruba | 0.495 | 0.836 | 0.932 |
| Milan | 0.488 | 0.760 | 0.902 |
| Cairo | 0.505 | 0.892 | 0.987 |

The transformer catches skipped transitions and missing context. It does not detect the wrong hour yet, which is at chance. The larger model gives no clear gain over the small one.
