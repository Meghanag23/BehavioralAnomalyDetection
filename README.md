# Behavioral Anomaly Detection in Smart Homes

MS thesis project: Meghana Reddy Gavinolla,
University of Washington Bothell.

Thesis: *Usable Physical Security for the Home: Behavioral Routine Modeling for Smart Home Behavioral Anomaly Detection Using LLM-Powered Anomaly Narration.*

The idea is to learn what is normal for one household and flag events that break that routine, instead of alerting on every sensor trigger. A small GPT-2 style transformer reads a window of sensor events and predicts the next one. The perplexity of a window is its anomaly score.

## Data
CASAS smart home data from Washington State University: Aruba, Milan and Cairo. The data is not stored in this repo. Download it from the CASAS site and place each home's file under `data/<home>/` (for example `data/aruba/aruba.csv`).

Each sensor reading becomes a token such as `Bedroom ON`. Windows hold 64 events and move forward by 32.

## What is in the repo
- `src/tokenizer.py`: loads the CASAS files, builds tokens and windows
- `src/anomaly_injection.py`: injects three anomaly types (inactive time, skipped transition, missing context)
- `src/baseline_models.py`: Isolation Forest and One-Class SVM baselines with the locked protocol
- `src/sensor_gpt.py`: the transformer (small `poc` and large `plan` presets)
- `src/train_sensor_gpt.py`: trains the transformer per home and scores perplexity
- `tests/test_sensor_gpt.py`: unit tests for the model
- `results/`: baseline and transformer results
- `SPRINTS.md`: sprint by sprint record of the work

Older scripts (`train.py`, `transformer_model.py`, `perplexity_scorer.py`, `evaluate.py`, `baselines.py`) are the first proof of concept and are kept for history.

## Evaluation protocol
Chronological split (about 72% train, 8% validation, 20% test, with a gap between parts). The model trains on normal windows only. Anomalies are injected into the validation and test sets (30% of windows) and redrawn over five seeds. The F1 threshold is chosen on validation only. AUC is the main metric.

## Results so far (mean AUC over five seeds)

| Home | Small transformer | Large transformer | Best baseline |
|---|---|---|---|
| Aruba | 0.754 | 0.757 | 0.638 |
| Milan | 0.717 | 0.714 | 0.617 |
| Cairo | 0.795 | 0.798 | 0.664 |

The transformer detects skipped transitions and missing context well. It does not yet detect events at the wrong hour.

## How to run
From the repo root with the virtual environment active (needs torch, pandas, numpy, scikit-learn, mlflow and pytest):

```
python -m pytest tests/test_sensor_gpt.py -v
python src/validate_injection.py
python src/train_sensor_gpt.py --smoke
```

`--smoke` runs one short epoch on a small subset, prints a time estimate and saves nothing. Full training and the baseline script overwrite saved results, so run them only when you mean to.

## Status
- [x] Tokenizer and windows
- [x] Synthetic anomaly injection
- [x] Isolation Forest and One-Class SVM baselines (locked)
- [x] Transformer and perplexity scoring on three homes
- [ ] Training history ablation and time features study (RQ2)
- [ ] LLM narration layer
- [ ] User study

Planned work is in the thesis proposal.
