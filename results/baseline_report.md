# Baseline results (Isolation Forest, One-Class SVM)

Protocol: W=64, stride=32, chronological split, validation-calibrated threshold, 30% anomalous eval windows (10% per type), mean ± std over 5 injected test sets.

**Read AUC and AP first.** F1 depends on a threshold and on prevalence; "flag-all F1" is the F1 of a classifier that flags every window, so an F1 at or below it is not evidence of detection.

## Aruba

1,602,821 events → 50,087 windows, vocab 24. Test set: {'normal': 3506, 'type1': 501, 'type2': 501, 'type3': 501}.

| Model | Features | AUC | AP | F1 | Flag-all F1 | Precision | Recall | AUC inactive_time | AUC skipped_transition | AUC missing_context |
|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | bot | 0.490 ± 0.007 | 0.297 ± 0.006 | 0.461 ± 0.001 | 0.462 | 0.300 ± 0.000 | 0.990 ± 0.002 | 0.495 ± 0.007 | 0.508 ± 0.014 | 0.468 ± 0.009 |
| one_class_svm | bot | 0.638 ± 0.006 | 0.437 ± 0.008 | 0.476 ± 0.007 | 0.462 | 0.354 ± 0.005 | 0.724 ± 0.010 | 0.509 ± 0.009 | 0.554 ± 0.008 | 0.851 ± 0.006 |
| isolation_forest | bot_time | 0.500 ± 0.008 | 0.301 ± 0.007 | 0.462 ± 0.001 | 0.462 | 0.301 ± 0.001 | 0.989 ± 0.003 | 0.528 ± 0.010 | 0.506 ± 0.013 | 0.466 ± 0.006 |
| one_class_svm | bot_time | 0.549 ± 0.010 | 0.333 ± 0.007 | 0.463 ± 0.001 | 0.462 | 0.303 ± 0.001 | 0.986 ± 0.002 | 0.511 ± 0.012 | 0.538 ± 0.010 | 0.599 ± 0.013 |
| isolation_forest | bot_time_bigram | 0.493 ± 0.005 | 0.296 ± 0.004 | 0.460 ± 0.001 | 0.462 | 0.301 ± 0.001 | 0.978 ± 0.002 | 0.505 ± 0.010 | 0.500 ± 0.013 | 0.475 ± 0.008 |
| one_class_svm | bot_time_bigram | 0.524 ± 0.007 | 0.330 ± 0.011 | 0.463 ± 0.002 | 0.462 | 0.308 ± 0.001 | 0.937 ± 0.004 | 0.496 ± 0.009 | 0.554 ± 0.017 | 0.523 ± 0.006 |

## Milan

421,392 events → 13,167 windows, vocab 24. Test set: {'normal': 921, 'type1': 132, 'type2': 132, 'type3': 132}.

| Model | Features | AUC | AP | F1 | Flag-all F1 | Precision | Recall | AUC inactive_time | AUC skipped_transition | AUC missing_context |
|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | bot | 0.487 ± 0.014 | 0.293 ± 0.010 | 0.455 ± 0.005 | 0.462 | 0.300 ± 0.003 | 0.938 ± 0.011 | 0.504 ± 0.026 | 0.499 ± 0.029 | 0.459 ± 0.010 |
| one_class_svm | bot | 0.617 ± 0.022 | 0.402 ± 0.016 | 0.465 ± 0.005 | 0.462 | 0.308 ± 0.003 | 0.943 ± 0.009 | 0.504 ± 0.022 | 0.525 ± 0.035 | 0.822 ± 0.021 |
| isolation_forest | bot_time | 0.499 ± 0.018 | 0.303 ± 0.013 | 0.457 ± 0.005 | 0.462 | 0.304 ± 0.003 | 0.923 ± 0.009 | 0.550 ± 0.025 | 0.500 ± 0.024 | 0.447 ± 0.014 |
| one_class_svm | bot_time | 0.573 ± 0.032 | 0.345 ± 0.023 | 0.459 ± 0.023 | 0.462 | 0.336 ± 0.016 | 0.724 ± 0.040 | 0.648 ± 0.034 | 0.500 ± 0.047 | 0.571 ± 0.031 |
| isolation_forest | bot_time_bigram | 0.489 ± 0.013 | 0.289 ± 0.008 | 0.460 ± 0.002 | 0.462 | 0.302 ± 0.001 | 0.973 ± 0.004 | 0.502 ± 0.024 | 0.500 ± 0.010 | 0.465 ± 0.017 |
| one_class_svm | bot_time_bigram | 0.521 ± 0.016 | 0.318 ± 0.008 | 0.452 ± 0.008 | 0.462 | 0.310 ± 0.005 | 0.839 ± 0.014 | 0.522 ± 0.027 | 0.554 ± 0.021 | 0.486 ± 0.017 |

## Cairo

647,487 events → 20,232 windows, vocab 18. Test set: {'normal': 1414, 'type1': 202, 'type2': 202, 'type3': 202}.

| Model | Features | AUC | AP | F1 | Flag-all F1 | Precision | Recall | AUC inactive_time | AUC skipped_transition | AUC missing_context |
|---|---|---|---|---|---|---|---|---|---|---|
| isolation_forest | bot | 0.500 ± 0.011 | 0.300 ± 0.009 | 0.454 ± 0.003 | 0.462 | 0.298 ± 0.002 | 0.959 ± 0.007 | 0.508 ± 0.019 | 0.507 ± 0.017 | 0.485 ± 0.023 |
| one_class_svm | bot | 0.664 ± 0.014 | 0.508 ± 0.015 | 0.495 ± 0.011 | 0.462 | 0.455 ± 0.010 | 0.542 ± 0.012 | 0.475 ± 0.026 | 0.563 ± 0.018 | 0.953 ± 0.006 |
| isolation_forest | bot_time | 0.501 ± 0.011 | 0.300 ± 0.008 | 0.457 ± 0.003 | 0.462 | 0.303 ± 0.002 | 0.937 ± 0.007 | 0.528 ± 0.016 | 0.494 ± 0.018 | 0.482 ± 0.023 |
| one_class_svm | bot_time | 0.568 ± 0.020 | 0.344 ± 0.018 | 0.459 ± 0.007 | 0.462 | 0.328 ± 0.005 | 0.766 ± 0.009 | 0.488 ± 0.026 | 0.517 ± 0.021 | 0.699 ± 0.022 |
| isolation_forest | bot_time_bigram | 0.496 ± 0.009 | 0.296 ± 0.005 | 0.460 ± 0.000 | 0.462 | 0.299 ± 0.000 | 0.991 ± 0.002 | 0.513 ± 0.020 | 0.487 ± 0.013 | 0.489 ± 0.028 |
| one_class_svm | bot_time_bigram | 0.527 ± 0.013 | 0.319 ± 0.010 | 0.465 ± 0.005 | 0.462 | 0.307 ± 0.003 | 0.959 ± 0.010 | 0.502 ± 0.023 | 0.508 ± 0.014 | 0.570 ± 0.029 |

## How to read the per-type columns

- inactive_time changes only the HOUR of one position, never a token. `bot` has no time information, so it cannot see this type; the time-aware sets can only see it when the changed hour moves into a different 6-hour period.
- missing_context writes the <UNK> token, which never occurs in normal training windows. A bag-of-tokens model can therefore detect it from the <UNK> count alone; a high AUC on this type reflects that property of the injection.

## Feature sets

- `bot` — bag of tokens (token counts) — the Sprint 2 style baseline; blind to order and time
- `bot_time` — bag of tokens split into four 6-hour periods — adds time of day, still blind to order
- `bot_time_bigram` — bot_time + adjacent-token pair counts — adds local order (strongest classical baseline)

Hyper-parameters (fixed, not tuned on test): IsolationForest n_estimators=200; OneClassSVM rbf, gamma=scale, nu=0.1, trained on at most 10,000 windows after standardisation.
