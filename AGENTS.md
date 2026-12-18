driver: cursor

Portfolio demo that classifies email body text as phishing or legitimate. It builds a synthetic 400-email set, adds seven hand-crafted features plus TF-IDF, and trains a Random Forest. Batch script, not a mail filter.

Stack: Python 3.10+ (verified 3.14.6), scikit-learn, pandas, NumPy, matplotlib, seaborn. Dependencies live only in requirements.txt. No tests, linter, or CI.

Verified from the repo root with uv 0.11.31:

- uv run --with-requirements requirements.txt python phishing_classifier.py
- uv run --with-requirements requirements.txt python visualize_results.py

README also shows pip install -r requirements.txt and bare python. Those were not run. System Python has no scikit-learn. There is no build, test, or lint command.

Layout:

- phishing_classifier.py — generate data, train, evaluate, demo
- visualize_results.py — five charts from the results JSON
- data/email_dataset.csv — generated dataset (tracked)
- results/evaluation_results.json — generated metrics (tracked)
- Screenshots/ — five committed charts

Non-negotiables:

- README.md is the source of truth for metrics, limitations, and the public author line (Mahmoud Al Kurdi). Do not add private contact details.
- The dataset is synthetic. A perfect test score means the task is easy, not that the model is production-ready.
- Running the scripts rewrites data/email_dataset.csv, results/evaluation_results.json, and the chart PNGs. visualize_results.py writes to screenshots/; git tracks Screenshots/. On Windows that is one folder. Do not commit regenerated outputs unless asked.
- No secrets and no .env. License is MIT, copyright 2026 KM-it-ops.

Done: both commands above exit 0. For a chart or README metric change, compare Screenshots/ and the README table to results/evaluation_results.json. Leave regenerated files unstaged unless asked.
