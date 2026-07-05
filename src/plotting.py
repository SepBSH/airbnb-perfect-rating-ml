"""Plotting utilities: learning curves, fitting curves, ROC comparisons,
regularization curves, and feature-importance charts."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve


def _maybe_save(save_path):
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')


# ---------------------------------------------------------------------------
# Learning / fitting curves
# ---------------------------------------------------------------------------

def plot_learning_curve(model, X_train, y_train, X_val, y_val,
                        title='Learning Curve', save_path=None,
                        n_points=10, verbose=True):
    """Train `model` on growing fractions of the training data and plot
    train vs validation accuracy."""
    train_sizes = np.linspace(0.1, 1.0, n_points)
    train_accs, val_accs = [], []
    for size in train_sizes:
        n = int(size * len(X_train))
        X_sub, y_sub = X_train[:n], y_train[:n]
        model.fit(X_sub, y_sub)
        train_accs.append(accuracy_score(y_sub, model.predict(X_sub)))
        val_accs.append(accuracy_score(y_val, model.predict(X_val)))
        if verbose:
            print(f'Training size: {n} - Train Acc: {train_accs[-1]:.4f} '
                  f'- Val Acc: {val_accs[-1]:.4f}')

    plt.figure(figsize=(10, 6))
    plt.plot(train_sizes * 100, train_accs, label='Training Accuracy',
             marker='o', color='steelblue')
    plt.plot(train_sizes * 100, val_accs, label='Validation Accuracy',
             marker='x', color='darkorange')
    plt.title(title, fontsize=16)
    plt.xlabel('Training Data Size (%)', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.ylim(0.5, 1.0)
    plt.legend()
    plt.grid(True)
    _maybe_save(save_path)
    plt.show()


def plot_fitting_curve(complexities, train_errors, val_errors,
                       optimal_complexity=None,
                       xlabel='Model Complexity',
                       title='Fitting Curve', save_path=None):
    """Train vs validation error as a function of model complexity
    (e.g., number of estimators / boosting rounds / ccp_alpha)."""
    plt.figure(figsize=(8, 6))
    plt.plot(complexities, train_errors, label='Training Error', marker='o',
             color='blue', linestyle='-')
    plt.plot(complexities, val_errors, label='Validation Error', marker='x',
             color='red', linestyle='-')
    if optimal_complexity is not None:
        plt.axvline(x=optimal_complexity, color='grey', linestyle='--',
                    label=f'Optimal: {optimal_complexity}')
    plt.xlabel(xlabel, fontsize=14)
    plt.ylabel('Error', fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_regularization_curve(lambdas, accs, best_lambda,
                              title='Lasso Regularization Curve (Accuracy vs λ)',
                              save_path=None):
    """Validation accuracy vs regularization strength (log-scale lambda)."""
    plt.figure(figsize=(8, 6))
    plt.plot(lambdas, accs, color='mediumpurple', linewidth=2,
             label='Validation Accuracy')
    plt.axvline(x=best_lambda, linestyle='--', color='black', linewidth=2,
                label=f'Best λ: {best_lambda:.4f}')
    plt.xlabel('λ', fontsize=14)
    plt.xscale('log')
    plt.ylabel('Accuracy', fontsize=14)
    plt.title(title, fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# ROC comparison
# ---------------------------------------------------------------------------

def plot_roc_comparison(y_val, model_probs, best_model_name=None,
                        cutoff_point=None, title='ROC Curves',
                        save_path=None):
    """Overlay ROC curves for several models.

    Parameters
    ----------
    model_probs : dict {model_name: predicted probabilities on y_val}
    cutoff_point : optional (fpr, tpr, cutoff) tuple to annotate the chosen
        operating point of the best model.
    """
    colors = ['navy', 'steelblue', 'teal', 'forestgreen', 'mediumpurple',
              'darkorange']
    plt.figure(figsize=(12, 8))
    for i, (name, probs) in enumerate(model_probs.items()):
        fpr, tpr, _ = roc_curve(y_val, probs)
        is_best = (name == best_model_name)
        plt.plot(fpr, tpr, color=colors[i % len(colors)],
                 lw=3 if is_best else 2,
                 linestyle='-' if is_best else '--', label=name)
    x = np.linspace(0, 1, 10)
    plt.plot(x, x, color='grey', lw=1, ls='--', label='Baseline')
    if cutoff_point is not None:
        fpr_pt, tpr_pt, cutoff = cutoff_point
        plt.axvline(x=fpr_pt, color='black', linestyle='--', lw=1)
        plt.text(x=fpr_pt + 0.01, y=tpr_pt + 0.05,
                 s=f'Cutoff = {cutoff:.2f}', color='lightcoral')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_auc_comparison(y_val, model_probs, title='AUC Comparison Across Models',
                        save_path=None):
    """Bar chart of validation AUC for each model."""
    names = list(model_probs.keys())
    aucs = [roc_auc_score(y_val, p) for p in model_probs.values()]
    colors = ['navy', 'steelblue', 'teal', 'forestgreen', 'mediumpurple']

    plt.figure(figsize=(10, 6))
    bars = plt.bar(names, aucs, color=colors[:len(names)])
    plt.ylim(0.5, 1.0)
    plt.ylabel('AUC Score')
    plt.title(title)
    for bar, score in zip(bars, aucs):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f'{score:.3f}', ha='center', va='bottom')
    plt.grid(axis='y', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

def plot_feature_importance(imp_df, feature_col='Features',
                            importance_col='Importances',
                            title='Feature Importance', top_n=20,
                            color='navy', save_path=None):
    """Horizontal bar chart of the top_n most important features."""
    df = imp_df.sort_values(by=importance_col, ascending=False).head(top_n)
    df = df.sort_values(by=importance_col, ascending=True)
    plt.figure(figsize=(8, max(6, top_n * 0.4)))
    plt.barh(df[feature_col], df[importance_col], color=color, alpha=0.8)
    plt.xlabel('Importance', fontsize=14)
    plt.title(title, fontsize=16)
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_ngram_importance(imp_df, column_name, top_n=50, save_path=None):
    """Seaborn bar plot of the top n-grams for one text column."""
    df = imp_df.sort_values(by='Importances', ascending=False).head(top_n)
    plt.figure(figsize=(10, 20))
    sns.barplot(data=df, x='Importances', y='Features')
    plt.title(f"Top {top_n} important n-grams from '{column_name}'")
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()


def plot_lasso_coefficients(nonzero_coefs, title='Non-Zero Lasso Coefficients',
                            top_n=None, save_path=None):
    """Horizontal bar chart of (optionally top_n) non-zero Lasso coefficients."""
    df = nonzero_coefs if top_n is None else nonzero_coefs.head(top_n)
    plt.figure(figsize=(8, max(6, len(df) * 0.25)))
    plt.barh(df['Feature'], df['Coefficient'], color='mediumpurple', alpha=0.8)
    plt.xlabel('Coefficient Value')
    plt.title(title)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    _maybe_save(save_path)
    plt.show()
