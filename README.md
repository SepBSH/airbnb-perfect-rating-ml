# Predicting Perfect Airbnb Rating Scores with Machine Learning

Binary classification of whether an Airbnb listing earns a **perfect rating score** (YES/NO), built on ~92,000 listings with structured, geospatial, and free-text features. Developed as the final project for BUDT758D (Data Mining & Predictive Analytics) in the UMD Smith MSBA program, structured as a Kaggle-style class competition.

**Competition metric:** maximize True Positive Rate subject to **False Positive Rate ≤ 0.10**, so every model's probability cutoff is chosen on the ROC curve rather than defaulting to 0.5.

## Results

| Model | Validation Acc. | Held-out Acc. | TPR | FPR | Cutoff |
|---|---|---|---|---|---|
| Logistic Regression (baseline) | 0.7606 | – | – | – | 0.50 |
| Lasso Logistic (C = 174.75) | 0.7617 | 0.7628 | 0.4097 | 0.0972 | 0.4812 |
| Pruned Decision Tree (α = 7.3e-4) | 0.7447 | 0.7357 | 0.2275 | – | – |
| Random Forest (2000 trees) | 0.7610 | 0.7646 | 0.4165 | 0.0951 | 0.4349 |
| Gradient Boosting (1200 est., lr 0.03) | 0.7742 | 0.7763 | 0.4520 | 0.0930 | 0.4905 |
| **XGBoost (1000 rounds, depth 5)** | **0.7769** | **0.7817** | **0.4732** | **0.0939** | **0.5013** |

XGBoost was the best model by both AUC and TPR-at-constrained-FPR, and generated the final competition predictions.

## Highlights

- **Text mining pipeline** over 10 free-text listing columns (description, house rules, host bio, neighborhood overview, ...): custom NLTK tokenizer (stemming + stopword removal), per-column CountVectorizer (uni- to tri-grams), Random Forest n-gram ranking to build a general vocabulary, and a final importance-ranked set of 50 `text_ngram_*` model features. RF-based vocabulary selection beat a Lasso-based ranking head-to-head (AUC 0.554 vs 0.506).
- **Feature engineering**: price per person, property-category grouping, host tenure and response/acceptance levels with explicit MISSING flags, amenity/feature expansion, KNN zipcode imputation from lat/lon, and K-Means (K=60) location clusters — 271 model features total.
- **Disciplined evaluation**: stratified train / validation / held-out split (69,970 / 17,493 / 4,604), learning curves and fitting curves for every model family, and ROC-based cutoff selection matched to the competition constraint.

## Repository structure

```
airbnb-perfect-rating-ml/
├── notebooks/
│   └── airbnb_perfect_rating_results.ipynb   # Full results walkthrough
├── src/
│   ├── data_preparation.py   # Loading, cleaning, feature engineering, splits
│   ├── text_mining.py        # Tokenizer, n-gram selection, text features
│   ├── models.py             # Model definitions, tuning, cutoff selection
│   └── plotting.py           # Learning/fitting/ROC/importance plots
├── figures/                  # Saved charts from the original analysis
├── data/                     # Not distributed (see data/README.md)
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/airbnb_perfect_rating_results.ipynb
```

The notebook renders all results and figures without the data. To re-run the pipeline end-to-end, place the course CSVs in `data/` (see `data/README.md`) and execute the code cells, which call the `src/` modules:

```python
from src import data_preparation as prep, text_mining as tm, models, plotting

train_x, train_y, test_x = prep.load_data('data')
data = prep.engineer_features(prep.clean_data(prep.combine_train_test(train_x, test_x)))
...
```

## Team

Group 09 — BUDT758D, Spring 2025, Robert H. Smith School of Business, University of Maryland.
