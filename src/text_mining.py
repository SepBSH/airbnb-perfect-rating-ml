"""Text mining for the 10 free-text listing columns (access, description,
host_about, house_rules, interaction, name, neighborhood_overview, notes,
summary, transit).

Approach
--------
1. custom_tokenizer      — lowercase, strip digits/punctuation, NLTK word
   tokenization, stopword removal, Snowball stemming.
2. For each text column: fit a CountVectorizer (uni- to tri-grams,
   min_df=20, max_df=0.5, max_features=5000), then rank n-grams with a
   Random Forest and keep the top 50.  (RF beat a Lasso ranking in a
   head-to-head XGBoost evaluation: AUC 0.554 vs 0.506 on `access`.)
3. Accumulate the selected n-grams into a general vocabulary.
4. Vectorize the combined text of all columns with that vocabulary, then
   keep the top-k n-grams by a final Random Forest importance ranking as
   `text_ngram_*` model features.
"""

import re
import string

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer

import nltk
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

RANDOM_STATE = 13

for resource in ['stopwords', 'punkt', 'punkt_tab']:
    try:
        nltk.data.find(f'corpora/{resource}' if resource == 'stopwords'
                       else f'tokenizers/{resource}')
    except LookupError:
        nltk.download(resource, quiet=True)

_STEMMER = SnowballStemmer('english')
_STOP_WORDS = set(stopwords.words('english'))


def custom_tokenizer(text):
    """Lowercase -> remove digits -> remove punctuation -> tokenize ->
    remove stopwords -> Snowball stemming."""
    text = str.lower(text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    tokens = [w for w in tokens if w not in _STOP_WORDS]
    return [_STEMMER.stem(t) for t in tokens]


def make_column_vectorizer(max_features=5000):
    """CountVectorizer used for each individual text column."""
    return CountVectorizer(
        tokenizer=custom_tokenizer,
        ngram_range=(1, 3),
        min_df=20,
        max_df=0.5,
        max_features=max_features,
    )


def select_top_ngrams_rf(texts, target, top_n=50, n_estimators=300,
                         max_features_rf=15, random_state=RANDOM_STATE):
    """Vectorize one text column and rank its n-grams with a Random Forest.

    Parameters
    ----------
    texts : pd.Series of raw text (NaNs are dropped together with target)
    target : pd.Series binary target aligned with texts

    Returns
    -------
    imp_df : DataFrame with columns [Features, Importances], top_n rows
    vocab  : set of the selected n-grams
    """
    df = pd.DataFrame({'text': texts, 'y': target}).dropna()
    vectorizer = make_column_vectorizer()
    dtm = vectorizer.fit_transform(df['text'])

    rf = RandomForestClassifier(n_estimators=n_estimators,
                                max_features=max_features_rf,
                                random_state=random_state, n_jobs=-1)
    rf.fit(dtm, df['y'])

    imp_df = pd.DataFrame({
        'Features': vectorizer.get_feature_names_out(),
        'Importances': rf.feature_importances_,
    }).sort_values(by='Importances', ascending=False).head(top_n)

    return imp_df, set(imp_df['Features'].values)


def build_general_vocab(train_text, text_columns, target, top_n=50,
                        verbose=True):
    """Run select_top_ngrams_rf on every text column and union the results.

    Returns (general_vocab, per_column_importances dict).
    """
    general_vocab = set()
    per_column = {}
    for col in text_columns:
        imp_df, vocab = select_top_ngrams_rf(train_text[col], target, top_n)
        general_vocab.update(vocab)
        per_column[col] = imp_df
        if verbose:
            print(f'{col}: selected {len(vocab)} n-grams '
                  f'(vocab size now {len(general_vocab)})')
    return general_vocab, per_column


def vectorize_combined_text(data, text_columns, general_vocab):
    """Concatenate all text columns per row and vectorize with the general
    vocabulary. Returns (X_full_dtm sparse matrix, fitted vectorizer,
    combined_text Series)."""
    combined = data[text_columns].fillna('').agg(' '.join, axis=1)
    final_vectorizer = CountVectorizer(
        tokenizer=custom_tokenizer,
        ngram_range=(1, 3),
        vocabulary=general_vocab,
    )
    X_full_dtm = final_vectorizer.fit_transform(combined)
    return X_full_dtm, final_vectorizer, combined


def select_final_ngram_features(X_full_dtm, final_vectorizer, is_train_mask,
                                y_train, top_k=50, n_estimators=300,
                                max_features_rf=15,
                                random_state=RANDOM_STATE):
    """Rank the general-vocabulary n-grams with a Random Forest fit on the
    training rows and return a DataFrame of the top_k as model features
    named `text_ngram_<term>` (one row per row of X_full_dtm)."""
    X_train_dtm = X_full_dtm[np.asarray(is_train_mask)]
    rf = RandomForestClassifier(n_estimators=n_estimators,
                                max_features=max_features_rf,
                                random_state=random_state, n_jobs=-1)
    rf.fit(X_train_dtm, y_train)

    feat_names = final_vectorizer.get_feature_names_out()
    top_idx = np.argsort(rf.feature_importances_)[::-1][:top_k]
    top_terms = feat_names[top_idx]

    ngram_df = pd.DataFrame(
        X_full_dtm[:, top_idx].toarray(),
        columns=[f'text_ngram_{t}' for t in top_terms],
    )
    importances = pd.DataFrame({
        'Features': feat_names,
        'Importances': rf.feature_importances_,
    }).sort_values(by='Importances', ascending=False)
    return ngram_df, importances


def save_dtm(X_full_dtm, path='X_full_dtm.npz'):
    sparse.save_npz(path, X_full_dtm)


def load_dtm(path='X_full_dtm.npz'):
    return sparse.load_npz(path)
