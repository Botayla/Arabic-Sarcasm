# Arabic Tweet Sentiment Analysis (ArSarcasm)

Three-class sentiment classification (**negative / neutral / positive**) of Arabic tweets, comparing recurrent models trained from scratch (RNN, GRU, LSTM) with a fine-tuned **MARBERTv2** transformer.

> Although the dataset is called ArSarcasm, the task here is **sentiment classification**, not sarcasm detection. The sarcasm and dialect labels are used only for error analysis.

## Highlights

- Duplicate and train/test leakage removal, **before and after** text cleaning.
- Cleaning decisions based on how each element relates to sentiment.
- RNN vs. GRU vs. LSTM comparison over 3 random seeds.
- Best result: **MARBERTv2, validation macro-F1 = 0.757**.
- Error analysis by dialect and sarcasm.

## Dataset

[ArSarcasm](https://github.com/iabufarha/ArSarcasm): Arabic tweets labelled for sentiment, sarcasm and dialect.

| Stage | Train rows |
|---|---|
| Original | 8,437 |
| After removing duplicates, conflicting labels and leakage (raw text) | 8,362 |
| After repeating the checks on cleaned text | 7,949 |

Final split (stratified, `random_state=42`):

| Split | Rows | Neutral | Negative | Positive |
|---|---|---|---|---|
| Train | 6,359 | 50.2% | 33.7% | 16.1% |
| Validation | 1,590 | 50.2% | 33.6% | 16.2% |
| Test | 2,110 | 51.1% | 33.9% | 15.0% |

The test rows were not removed or relabelled. Leakage was fixed on the training side.

## Text Cleaning

Sentiment distribution of tweets with and without each element (training set):

| Element | Observation | Decision |
|---|---|---|
| URL | Neutral share rises from 35% to 71% | Replace with a `URL` token |
| Emoji | Positive share rises from 14% to 34% | Keep, separated by spaces |
| Mention | No visible difference | Remove |
| Retweet marker | Weak difference | Remove |

These are correlations, not causal effects.

Other steps: strip outer quotes, remove truncated fragments, turn hashtags into words, remove diacritics (tashkeel), elongation (tatweel) and emoji variation selectors, and normalise whitespace.

## Models

### Recurrent models

- Punctuation-aware whitespace tokenizer.
- Vocabulary of 9,577 tokens built from the training split only (minimum frequency 2).
- Maximum length 30, with packed padded sequences.
- Embedding size 100 (learned from scratch), hidden size 128, one layer, dropout 0.5.
- Adam (lr = 1e-3), batch size 64, 10 epochs, gradient clipping at 1.0.

### MARBERTv2

- [`UBC-NLP/MARBERTv2`](https://huggingface.co/UBC-NLP/MARBERTv2), fine-tuned on the cleaned text.
- Maximum length 32, batch size 32, 4 epochs.
- AdamW (lr = 2e-5, weight decay = 0.01), gradient clipping at 1.0.

Cleaning also helped the MARBERTv2 tokenizer: the unknown-token rate fell from **11.5%** on raw tweets to **0.7%** on cleaned tweets.

The best checkpoint of each run is selected by validation macro-F1.

## Results

All results are on the **validation set**. Macro-F1 is the main metric because the classes are imbalanced.

### Model comparison

All models in this table use **class-weighted cross-entropy**.

| Model | Runs | Macro-F1 |
|---|---|---|
| RNN | 3 seeds | 0.535 ± 0.010 |
| GRU | 3 seeds | 0.585 ± 0.005 |
| LSTM | 3 seeds | 0.588 ± 0.009 |
| **MARBERTv2** | 1 run | **0.757** |

GRU and LSTM perform about the same, and both are ahead of the plain RNN.

### Effect of class weights (LSTM, one run each)

| Loss | Accuracy | Macro-F1 | Positive recall | Positive F1 |
|---|---|---|---|---|
| Unweighted | 0.660 | 0.593 | 0.296 | 0.395 |
| Weighted | 0.628 | 0.594 | 0.486 | 0.457 |

Class weights improved the positive class at the cost of the others, mainly neutral. Overall macro-F1 did not change.

### MARBERTv2 per class

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.741 | 0.860 | 0.796 | 535 |
| Neutral | 0.815 | 0.767 | 0.790 | 798 |
| Positive | 0.748 | 0.634 | 0.686 | 257 |

Accuracy: 0.777

Confusion matrix (rows = true, columns = predicted):

| | Negative | Neutral | Positive |
|---|---|---|---|
| **Negative** | 460 | 71 | 4 |
| **Neutral** | 135 | 612 | 51 |
| **Positive** | 26 | 68 | 163 |

## Error Analysis (MARBERTv2)

| Group | Accuracy | Samples |
|---|---|---|
| Sarcastic | 85.5% | 248 |
| Not sarcastic | 76.2% | 1,342 |
| Egyptian | 79.8% | 381 |
| MSA | 78.3% | 1,052 |
| Gulf | 71.8% | 71 |
| Levantine | 65.4% | 81 |
| Maghrebi | 60.0% | 5 |

- The most frequent error is neutral predicted as negative (135 tweets).
- Positive is the hardest class.
- Small groups, especially Maghrebi, are too small to support conclusions.

## Limitations

- The **test set has not been evaluated**. Validation was also used to select checkpoints, so the reported scores may be optimistic.
- MARBERTv2 overfits: training F1 reaches 0.942 while validation F1 stays around 0.755.
- MARBERTv2 was trained only once.
- The recurrent models learn embeddings from scratch, and about 27% of validation tokens are unknown to them.

## Future Work

- Evaluate the final model on the test set.
- Ablation study on URLs and emojis.
- Pretrained Arabic embeddings (AraVec, FastText) for the recurrent models.
- Early stopping, stronger regularisation and more seeds for MARBERTv2.

## How to Run

1. Open `AraSarcasm.ipynb` in Google Colab and select a GPU runtime.
2. Run the cells in order. The dataset and MARBERTv2 are downloaded automatically.

Main libraries: `pandas`, `numpy`, `scikit-learn`, `torch`, `transformers`.

Run order matters: the class-weighted loss defined in the weighted LSTM cell is reused by the later experiments. Exact scores may differ between runs.

## References

- Abu Farha, I. and Magdy, W. (2020). *From Arabic Sentiment Analysis to Sarcasm Detection: The ArSarcasm Dataset.* OSACT4 Workshop, LREC 2020.
- Abdul-Mageed, M., Elmadany, A. and Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic.* ACL 2021.
