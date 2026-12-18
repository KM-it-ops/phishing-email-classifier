# Phishing Email Classifier

A machine learning pipeline that classifies emails as **phishing** or **legitimate** using text-based feature extraction and a Random Forest classifier.

## Goal

Demonstrate the ability to build an end-to-end ML pipeline for a cybersecurity use case: detecting phishing emails through feature engineering, model training, and evaluation.

## Tools & Technologies

- **Python 3.10+**
- **scikit-learn** — TF-IDF vectorization, Random Forest classifier, cross-validation
- **pandas / NumPy** — Data manipulation and numerical operations
- **matplotlib / seaborn** — Charts
- **Re (regex)** — Pattern matching for suspicious URLs, PII requests, typosquatting

## Architecture

```
Email Text
    │
    ├──► Hand-Crafted Features (7 features)
    │       • Urgency keyword score
    │       • Suspicious pattern count
    │           IP URLs, TLDs xyz/tk/ml/ga/cf/gq,
    │           PII phrases, typosquat shape
    │       • URL count
    │       • Uppercase character ratio
    │       • Exclamation mark count
    │       • Text length
    │       • Monetary reference flag
    │
    ├──► TF-IDF Features (200 features)
    │       • Unigrams and bigrams
    │       • English stop words removed
    │
    └──► Combined Feature Vector (207 features)
              │
              ▼
        Random Forest Classifier (100 trees)
              │
              ▼
        Prediction: PHISHING or LEGITIMATE
        + Confidence Score
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python phishing_classifier.py

# Generate visualizations (run after the classifier)
python visualize_results.py
```

This will:
1. Generate a synthetic dataset of 400 emails (200 phishing, 200 legitimate)
2. Extract hand-crafted + TF-IDF features
3. Train a Random Forest classifier with 80/20 train/test split
4. Run 5-fold cross-validation on the training split (320 emails)
5. Print evaluation metrics and top features
6. Demo 5 emails that are not the templates, using a second TF-IDF fit on all 400 rows
7. Save results to `results/evaluation_results.json`
8. Generate professional visualizations in `screenshots/`

## Results

On the committed synthetic dataset (400 emails, 200 phishing / 200 legitimate; `results/evaluation_results.json`). Accuracy, precision, recall, and F1 are scored on the 80-email held-out test set. 5-fold CV F1 is scored on the 320-email training split.

| Metric    | Score |
|-----------|-------|
| Accuracy  | 1.00 |
| Precision | 1.00 |
| Recall    | 1.00 |
| F1 Score  | 1.00 |
| 5-fold CV F1 | 0.9968 ± 0.0063 |

A perfect test score on synthetic, template-generated email means the task is too easy, not that the model is production-ready. The next step is a real corpus (see Limitations). Rerunning the pipeline regenerates these files.

## Visualizations

### Performance Metrics
![Performance Metrics](Screenshots/performance_metrics.png)

### Confusion Matrix
![Confusion Matrix](Screenshots/confusion_matrix.png)

### Top Detection Features
![Feature Importance](Screenshots/feature_importance.png)

### Cross-Validation Stability
![Cross-Validation Results](Screenshots/cross_validation.png)

The five dots are reconstructed from the mean and standard deviation. `results/evaluation_results.json` stores only `cv_f1_mean` and `cv_f1_std`.

### Dataset Composition
![Dataset Distribution](Screenshots/dataset_distribution.png)

## Key Features Detected

Saved importances in `results/evaluation_results.json` include:
- **Urgency language** — `urgency_score` counts phrases such as "act now", "immediately", and "expires"
- **Suspicious patterns** — `suspicious_patterns` counts IP-based links, TLDs xyz/tk/ml/ga/cf/gq, a typosquat shape, and PII phrases (SSN, bank details, passwords). PII is one input to this count.
- **URL count** — `url_count`
- **ALL CAPS text** — `caps_ratio`

`has_money_ref` is extracted with the other hand-crafted features. It is absent from the saved top 15 (the last entry is `tfidf_update` at 0.015).

## Limitations

- **Synthetic dataset**: Uses generated emails rather than a real-world corpus. Production deployment would require training on actual phishing/legitimate email datasets (e.g., Nazario corpus, IWSPA).
- **No header analysis**: This project reads body text only. SPF, DKIM, and sender reputation are not measured in this repo.
- **Limited adversarial robustness**: Adversarial testing was not performed. Evasion by phishing that mimics a legitimate tone is not measured in this repo.
- **Class balance assumption**: This file is a 50/50 split (200 phishing / 200 legitimate). Real-world phishing volume is not measured in this repo.
- **No deployment pipeline**: This is a batch analysis tool, not a real-time email filter.

## Lessons Learned

1. **Feature engineering matters**: Hand-crafted features and TF-IDF terms both appear in the saved top list (`tfidf_http` at 0.1735, then `suspicious_patterns` at 0.0836). This repo has no with/without comparison, so it does not show that the hand-crafted features raise the score.
2. **Evaluation beyond accuracy**: The script reports precision, recall, and F1. On this test set they are all 1.00. A preference for recall over precision is general practice that this run does not illustrate.
3. **Documentation is part of the work**: Clearly documenting limitations and assumptions demonstrates professional maturity and honest technical assessment.

## Author

Mahmoud Al Kurdi — [LinkedIn](https://www.linkedin.com/in/mahmoud-al-kurdi-it/) | [GitHub](https://github.com/KM-it-ops) | CompTIA Security+ | B.S. in Information Technologies, Cybersecurity concentration, SNHU | [Portfolio](https://km-it-ops.github.io/)
