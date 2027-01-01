# Hinglish Sentiment Analyzer

Can a small, CPU-friendly NLP model recognize sentiment when Hindi and English appear in the same sentence?

This project compares a majority-class baseline, word-level TF-IDF and character-level TF-IDF with linear SVMs on SentiMix 2020. The goal is not to claim state-of-the-art accuracy: it is to see what these simple models get right, and where they fail.

![Confusion matrices comparing the two models](confusion.png)

## Results

Macro F1 gives each sentiment class equal weight.

| Model | Dev macro F1 | Test macro F1 | Test accuracy |
| --- | ---: | ---: | ---: |
| Majority baseline | 0.182 | 0.179 | 36.66% |
| Word n-grams (1–2) | **0.599** | 0.642 | 63.78% |
| Character n-grams (3–5) | 0.595 | **0.652** | 64.78% |

The character model scored slightly better on the held-out test set, but the word model was selected using development macro F1, without choosing on test scores. The reported difference is not a statistical significance claim.

### A failure worth looking at

The word model predicts neutral for the original example **“Yaar service bilkul achhi nahi thi”**, even though the intended sentiment is negative. The character model also misses it. A likely reason is that n-gram features have limited ability to connect negation with sentiment words across a phrase. Both models also read a sarcastic cancellation example as neutral.

In the actual held-out test set, the word model misclassified 246 negative and 257 positive examples as neutral. That makes the neutral boundary a useful next target. The full confusion matrices and per-class scores are in [metrics.json](metrics.json). No actual social-media posts are reproduced here.

## Run it

Tested on Python 3.12. No GPU or API key is needed.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python sentiment.py download
python sentiment.py train
python sentiment.py predict "bahut badhiya yaar congratulations"
python -m unittest -v test_sentiment.py
```

The prediction command prints `positive` for the example above. Try your own sentence.

To use the interactive local demo:

```bash
python app.py
```

Open http://127.0.0.1:8000 in your browser. Enter text and compare the predicted label with your interpretation. The app listens only on your own computer; it does not transmit the entered text to a hosted service.

## Data and method

- Data: [SentiMix / SemEval-2020 Task 9](https://aclanthology.org/2020.semeval-1.100/) Hindi-English sentiment task.
- The original paper by Patwa et al. (2020) describes the labeled Hinglish and Spanglish social-media corpora. The original dataset release is at [Zenodo](https://doi.org/10.5281/zenodo.3974927).
- For reproducibility, `download` fetches the [Hinglish dataset mirror](https://huggingface.co/datasets/RTT1/SentiMix/tree/205f0391fc1f10320ec3c10708eaa27e88db04c7) at a fixed revision and checks every file against its SHA-256 digest. The mirror lists OpenRAIL. Use the data subject to the applicable source terms; no social-media text or trained weights are committed here.
- Use the provided train, development and test splits. The test labels file is joined by record ID. Normalize case, whitespace, URLs and mentions, including spaced mentions in the tokenized source. Remove exact duplicate normalized texts within and across splits in train, dev, test order.
- Original counts: 14,000 / 3,000 / 3,000. Kept after de-duplication: 13,993 / 2,998 / 2,998.
- Use the same training data and linear SVM settings for the two feature types; choose the final predictor on development macro F1. The raw files and locally trained model stay in ignored paths. The CLI and local browser demo use the model trained locally.
- Original illustrative phrases and all their model outputs are recorded in the metrics file. They are hand-written stress cases, not independent benchmark data.

## Limitations

Social-media sentiment is subjective. A tweet-trained classifier may not generalize to product reviews or conversational messages. Spelling variations, irony, mixed feelings and scope of negation need more context. The experiment is an educational baseline, not a reliable customer-feedback or moderation system.

A next step is to combine word and character features, then evaluate on a separate, independently labeled review set rather than tuning against this test set.
