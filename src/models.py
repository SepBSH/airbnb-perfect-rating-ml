"""Model definitions, hyperparameter tuning, and evaluation for the Airbnb
perfect-rating-score classifier.

Models
------
1. Logistic Regression baseline
2. Lasso-regularized Logistic Regression (C swept over a log grid)
3. Decision Tree with cost-complexity pruning (ccp_alpha sweep)
4. Random Forest (GridSearchCV)
5. Gradient Boosting (GridSearchCV)
6. XGBoost (manual grid search over depth / rounds / eta / gamma)

Evaluation protocol
-------------------
The competition metric was TPR at FPR <= 0.10, so every model's probability
cutoff is chosen with `find_cutoff_at_fpr` (max TPR subject to FPR <= 0.10)
and reported alongside validation and held-out ("generalization") accuracy.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve
from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 13


# ---------------------------------------------------------------------------
# Cutoff selection and evaluation
# ---------------------------------------------------------------------------

def find_cutoff_at_fpr(y_true, probs, max_fpr=0.10):
    """Pick the probability cutoff that maximizes TPR subject to
    FPR <= max_fpr (the competition's evaluation constraint).

    Returns (cutoff, tpr, fpr); (None, None, None) if no cutoff qualifies.
    """
    fpr, tpr, cutoffs = roc_curve(y_true, probs)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return None, None, None
    best = valid[np.argmax(tpr[valid])]
    return cutoffs[best], tpr[best], fpr[best]


def evaluate_at_cutoff(y_true, probs, cutoff):
    """Accuracy / TPR / FPR of hard classifications at a given cutoff."""
    preds = (np.asarray(probs) > cutoff).astype(int)
    acc = accuracy_score(y_true, preds)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    tpr = tp / (tp + fn) if (tp + fn) != 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) != 0 else 0
    return {'accuracy': acc, 'tpr': tpr, 'fpr': fpr}


# ---------------------------------------------------------------------------
# 1-2. Logistic Regression / Lasso
# ---------------------------------------------------------------------------

def fit_logistic_baseline(X_train, y_train):
    """Unregularized logistic regression baseline (liblinear)."""
    model = LogisticRegression(solver='liblinear', max_iter=1000)
    model.fit(X_train, y_train)
    return model


def tune_lasso(X_train, y_train, X_val, y_val,
               cs=None, verbose=False):
    """Sweep the L1 penalty strength C on validation accuracy.

    Returns (best_model, best_c, results DataFrame).
    Notebook result: best C = 174.75 (lambda = 0.00572).
    """
    if cs is None:
        cs = np.logspace(-6, 6, 100)
    accs = np.zeros(len(cs))
    for i, c in enumerate(cs):
        lasso = LogisticRegression(penalty='l1', solver='liblinear', C=c,
                                   max_iter=1000)
        lasso.fit(X_train, y_train)
        accs[i] = accuracy_score(y_val, lasso.predict(X_val))
        if verbose:
            print(f'C={c:.4g}  val acc={accs[i]:.4f}')
    best_c = cs[np.argmax(accs)]
    best_model = LogisticRegression(penalty='l1', solver='liblinear',
                                    C=best_c, max_iter=1000)
    best_model.fit(X_train, y_train)
    results = pd.DataFrame({'C': cs, 'lambda': 1 / cs, 'val_accuracy': accs})
    return best_model, best_c, results


def get_nonzero_lasso_coefs(model, feature_names):
    """Non-zero Lasso coefficients sorted by absolute magnitude."""
    coefs = pd.DataFrame({'Feature': feature_names,
                          'Coefficient': model.coef_.flatten()})
    nonzero = coefs[coefs['Coefficient'] != 0]
    return nonzero.reindex(
        nonzero['Coefficient'].abs().sort_values(ascending=False).index)


# ---------------------------------------------------------------------------
# 3. Pruned Decision Tree
# ---------------------------------------------------------------------------

def tune_pruned_tree(X_train, y_train, X_val, y_val, alphas=None,
                     random_state=RANDOM_STATE, verbose=False):
    """Cost-complexity pruning: sweep ccp_alpha on validation accuracy.

    Returns (best_model, best_alpha, results DataFrame).
    Notebook result: best alpha ~= 7.3e-4 -> 33 nodes / 17 leaves.
    """
    if alphas is None:
        alphas = np.logspace(-5, -1, 50)
    accs = np.zeros(len(alphas))
    for i, a in enumerate(alphas):
        tree = DecisionTreeClassifier(ccp_alpha=a, random_state=random_state)
        tree.fit(X_train, y_train)
        accs[i] = accuracy_score(y_val, tree.predict(X_val))
        if verbose:
            print(f'alpha={a:.2e}  val acc={accs[i]:.4f}')
    best_alpha = alphas[np.argmax(accs)]
    best_model = DecisionTreeClassifier(ccp_alpha=best_alpha,
                                        random_state=random_state)
    best_model.fit(X_train, y_train)
    results = pd.DataFrame({'ccp_alpha': alphas, 'val_accuracy': accs})
    return best_model, best_alpha, results


# ---------------------------------------------------------------------------
# 4. Random Forest
# ---------------------------------------------------------------------------

def tune_random_forest(X_train, y_train, param_grid=None, cv=3,
                       random_state=RANDOM_STATE):
    """GridSearchCV over the Random Forest.

    Notebook best params: {'min_samples_leaf': 2, 'n_estimators': 2000,
    'max_features': 'sqrt'}.
    """
    if param_grid is None:
        param_grid = {
            'n_estimators': [500, 1000, 2000],
            'min_samples_leaf': [1, 2, 5],
            'max_features': ['sqrt'],
        }
    rf = RandomForestClassifier(random_state=random_state, n_jobs=-1)
    grid = GridSearchCV(rf, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, pd.DataFrame(grid.cv_results_)


# ---------------------------------------------------------------------------
# 5. Gradient Boosting
# ---------------------------------------------------------------------------

def tune_gradient_boosting(X_train, y_train, param_grid=None, cv=3,
                           random_state=1234):
    """GridSearchCV over Gradient Boosting.

    Notebook best params: {'learning_rate': 0.03, 'max_depth': 6,
    'max_features': 'sqrt', 'n_estimators': 1200}.
    """
    if param_grid is None:
        param_grid = {
            'learning_rate': [0.03, 0.1],
            'max_depth': [3, 6],
            'max_features': ['sqrt'],
            'n_estimators': [600, 1200],
        }
    gbm = GradientBoostingClassifier(random_state=random_state)
    grid = GridSearchCV(gbm, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_, pd.DataFrame(grid.cv_results_)


def make_best_gbm(random_state=1234):
    """The tuned Gradient Boosting model from the notebook grid search."""
    return GradientBoostingClassifier(
        n_estimators=1200, learning_rate=0.03, max_depth=6,
        max_features='sqrt', ccp_alpha=0, random_state=random_state)


# ---------------------------------------------------------------------------
# 6. XGBoost
# ---------------------------------------------------------------------------

XGB_BEST_PARAMS = {
    'max_depth': 5,
    'eta': 0.05,
    'objective': 'binary:logistic',
    'verbosity': 0,
    'eval_metric': 'auc',
    'gamma': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
}
XGB_BEST_NUM_ROUNDS = 1000


def xgb_grid_search(dtrain, dvalid, y_val,
                    depths=(2, 5, 10, 20),
                    nrounds=(300, 500, 1000),
                    etas=(0.05, 0.1, 0.2, 0.3, 0.5),
                    gammas=(0, 1),
                    verbose=True):
    """Manual XGBoost grid search on validation accuracy (cutoff 0.5).

    Returns a results DataFrame; the notebook's best configuration is
    exported as XGB_BEST_PARAMS / XGB_BEST_NUM_ROUNDS.
    """
    results = []
    for depth in depths:
        for rounds in nrounds:
            for eta in etas:
                for gamma in gammas:
                    params = {
                        'max_depth': depth, 'eta': eta,
                        'objective': 'binary:logistic',
                        'eval_metric': 'auc', 'verbosity': 0,
                        'subsample': 0.8, 'colsample_bytree': 0.8,
                        'gamma': gamma,
                    }
                    bst = xgb.train(params, dtrain, num_boost_round=rounds,
                                    verbose_eval=False)
                    preds = bst.predict(dvalid)
                    acc = np.mean(np.where(preds > 0.5, 1, 0) == y_val)
                    if verbose:
                        print(f'{depth}, {rounds}, {eta}, {gamma}, {acc:.4f}')
                    results.append({'depth': depth, 'rounds': rounds,
                                    'eta': eta, 'gamma': gamma,
                                    'accuracy': acc})
    return pd.DataFrame(results)


def train_best_xgb(dtrain, params=None, num_boost_round=XGB_BEST_NUM_ROUNDS):
    """Train the tuned XGBoost model (the project's best performer:
    held-out accuracy 0.7817, TPR 0.4732 at FPR 0.0939)."""
    if params is None:
        params = XGB_BEST_PARAMS
    return xgb.train(params, dtrain, num_boost_round=num_boost_round,
                     verbose_eval=False)


def xgb_feature_importance(booster, importance_type='gain', top_n=20):
    """Top-n XGBoost features by gain importance."""
    scores = booster.get_score(importance_type=importance_type)
    df = pd.DataFrame(scores.items(), columns=['Feature', 'Importance'])
    return df.sort_values(by='Importance', ascending=False).head(top_n)


# ---------------------------------------------------------------------------
# Final predictions
# ---------------------------------------------------------------------------

def predict_labels(probs, cutoff, labels=('NO', 'YES')):
    """Convert probabilities to YES/NO labels at the chosen cutoff."""
    return [labels[1] if p > cutoff else labels[0] for p in probs]
