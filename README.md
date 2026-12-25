# Spam Message Classifier

Classifies English text messages as spam or legitimate ("ham") using TF-IDF and Naive Bayes. It is trained on the [SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection), a public set of 5,574 real messages, and includes a small desktop app.

## Results

Measured on 1,020 held-out messages that the model never saw in training:

| Metric (spam) | Score |
|---|---|
| Precision | 0.981 |
| Recall | 0.883 |
| F1 | 0.930 |

The model caught 106 of 120 spam messages and wrongly flagged 2 of 900 legitimate ones. Overall accuracy is 98.4%, but always answering "ham" would already score 88.2%, so precision and recall say more.

Five-fold cross-validation on the training set gives a spam F1 of 0.935, with a standard deviation of 0.015.

## How it works

1. **Clean:** lowercases the text and replaces links, email addresses, currency signs and numbers with tokens. In cross-validation, these tokens helped the model catch more spam.
2. **Remove duplicates:** drops messages that are identical after cleaning, which leaves 5,099. Otherwise, copies of one spam template could appear in both the training and test sets.
3. **Split:** keeps 20% for testing, with the same share of spam in both sets.
4. **Train:** fits TF-IDF on single words and word pairs, then Multinomial Naive Bayes. The settings were chosen with cross-validation on the training set only.

## Run it

```bash
pip install -r requirements.txt
python main.py                            # desktop app
python -m src.predict "Win a prize now"   # classify one message
python -m src.evaluate                    # reproduce the results
python -m src.train                       # retrain
python tests/test_classifier.py           # tests
```

The desktop app uses Tkinter, which some Linux systems install separately. scikit-learn is pinned so that the saved model loads.

## Limits

- It is trained on short English text messages collected before 2012, many from the UK and Singapore. Newer scams, email and other languages may give worse results.
- Ordinary messages about payments can be flagged. For example, "Your invoice for December is attached. Total due: $120." is classified as spam.
- It misses about 1 in 8 spam messages.

## License and data

The code is under the MIT license. The dataset has its own terms: see [data/README.md](data/README.md).
