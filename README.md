# Arabic Tweet Sentiment Analysis (ArSarcasm)

## Overview
3-class sentiment classification: RNN, GRU, LSTM vs. MARBERTv2.

## Data
Source link, class distribution, cleaning and leakage removal.

## Results (validation, macro-F1)
| Model | Macro-F1 |
|---|---|
| RNN (3 seeds) | 0.535 ± 0.010 |
| GRU (3 seeds) | 0.585 ± 0.005 |
| LSTM (3 seeds) | 0.588 ± 0.009 |
| MARBERTv2 (1 run) | 0.757 |

All models in this table use class-weighted loss.

## Test result
(add after evaluation)

## Limitations and future work
Overfitting, weak positive class, ablation study, more seeds for MARBERT.

## How to run
Open the notebook in Colab with a GPU.
