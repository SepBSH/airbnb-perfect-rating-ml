"""Data loading, cleaning, and feature engineering for the Airbnb
perfect-rating-score prediction project (BUDT758D, UMD Smith MSBA).

Pipeline
--------
1. load_data / combine_train_test  — stack train + test with an `is_train` flag
   so every transformation is applied consistently to both.
2. clean_data                      — type fixes and missing-value imputation.
3. engineer_features               — pricing, host, and listing-quality features.
4. expand_amenities / expand_features — CountVectorizer expansion of the
   comma-separated `amenities` and `features` columns into binary indicators.
5. impute_zipcodes_knn             — KNN imputation of missing zipcodes from
   latitude/longitude.
6. add_location_clusters           — KMeans clustering (K=60) of scaled
   geo features into a `location_cluster_2` feature.
7. build_model_matrix              — drop raw text/leaky columns, one-hot encode.
8. split_train_val_heldout         — stratified 5% held-out, then 80/20
   train/validation split (random_state=13).
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

RANDOM_STATE = 13

TEXT_FEATURES = ['access', 'description', 'host_about', 'house_rules',
                 'interaction', 'name', 'neighborhood_overview', 'notes',
                 'space', 'summary', 'transit']

LOCATION_COLS = ['state', 'zipcode', 'latitude', 'longitude',
                 'smart_location', 'jurisdiction_names']

STRUCTURED_COLS = ['price', 'weekly_price', 'monthly_price', 'property_type',
                   'room_type', 'square_feet', 'bathrooms', 'amenities',
                   'bedrooms', 'beds', 'bed_type', 'availability_30',
                   'availability_60', 'availability_90', 'availability_365',
                   'maximum_nights', 'minimum_nights', 'accommodates',
                   'cancellation_policy', 'cleaning_fee', 'extra_people',
                   'security_deposit', 'market', 'host_acceptance_rate',
                   'host_listings_count', 'host_response_rate',
                   'host_response_time', 'host_since', 'host_verifications',
                   'first_review', 'license', 'features', 'guests_included',
                   'is_train']

# Columns removed before modeling (raw text, raw location, leakage risks,
# and columns superseded by engineered features).
COLS_TO_DROP = [
    'weekly_price', 'monthly_price', 'extra_people',
    'host_acceptance_rate', 'host_response_rate', 'host_response_time',
    'minimum_nights', 'maximum_nights',
    'amenities', 'security_deposit', 'first_review', 'host_since',
    'host_verifications', 'license',
    'state', 'zipcode', 'latitude', 'longitude', 'smart_location',
    'jurisdiction_names', 'state_encoded', 'smart_location_encoded',
    'jurisdiction_encoded', 'zipcode_encoded',
    'access', 'description', 'host_about', 'house_rules', 'interaction',
    'name', 'neighborhood_overview', 'notes', 'space', 'summary', 'transit',
    'combined_text', 'features', 'first_review_missing',
    'missing_amenities', 'missing_features', 'perfect_rating_score',
]


# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------

def load_data(train_x_path='airbnb_train_x.csv',
              train_y_path='airbnb_train_y.csv',
              test_x_path='airbnb_test_x.csv'):
    """Load the raw train/test CSVs. Returns (train_x, train_y, test_x)."""
    train_x = pd.read_csv(train_x_path)
    train_y = pd.read_csv(train_y_path)
    test_x = pd.read_csv(test_x_path)
    return train_x, train_y, test_x


def combine_train_test(train_x, test_x):
    """Stack train and test vertically with an is_train flag so cleaning and
    feature engineering are applied identically to both."""
    train_x = train_x.copy()
    test_x = test_x.copy()
    train_x['is_train'] = 1
    test_x['is_train'] = 0
    return pd.concat([train_x, test_x], axis=0).reset_index(drop=True)


def encode_target(train_y):
    """Map perfect_rating_score YES/NO to 1/0."""
    y = train_y['perfect_rating_score'].astype('category')
    return y.map({'YES': 1, 'NO': 0})


# ---------------------------------------------------------------------------
# 2. Cleaning
# ---------------------------------------------------------------------------

def clean_data(full_data):
    """Select modeling columns, fix types, and impute missing values.

    - host_acceptance_rate: '%'-string -> float
    - cancellation_policy: 'super_strict_30' grouped into 'strict'
    - skewed money columns imputed with median; other numerics with mean
      (host_response_rate / host_acceptance_rate kept as-is so their
      missingness can become the MISSING level of a categorical feature).
    """
    full_data = full_data.copy()
    full_data['state'] = full_data['state'].str.lower()

    cols = STRUCTURED_COLS + TEXT_FEATURES + LOCATION_COLS
    data_clean = full_data[[c for c in cols if c in full_data.columns]].copy()

    data_clean['host_acceptance_rate'] = (
        data_clean['host_acceptance_rate'].str.replace('%', '', regex=False)
        .astype(float)
    )

    data_clean['cancellation_policy'] = data_clean['cancellation_policy'].map(
        lambda x: 'strict' if x in ['strict', 'super_strict_30'] else x
    )

    # Median imputation for skewed monetary columns
    for col in ['cleaning_fee', 'price', 'weekly_price', 'monthly_price',
                'security_deposit', 'bathrooms']:
        data_clean[col] = data_clean[col].fillna(data_clean[col].median())

    # Mean imputation for remaining numerics (except the response/acceptance
    # rates, whose missingness is informative)
    numerical_columns = data_clean.select_dtypes(include='number').columns
    numerical_columns = numerical_columns.drop(
        ['host_response_rate', 'host_acceptance_rate'])
    data_clean[numerical_columns] = data_clean[numerical_columns].apply(
        lambda x: x.fillna(x.mean()))

    return data_clean


# ---------------------------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(data_clean):
    """Create pricing, host-behavior, and listing-quality features."""
    data_clean = data_clean.copy()
    data_clean['property_type'] = data_clean['property_type'].fillna('UNKNOWN')

    data_clean = data_clean.assign(
        price_per_person=lambda x: x['price'] / x['accommodates'],
        has_cleaning_fee=lambda x: np.where(x['cleaning_fee'] == 0, 'NO', 'YES'),
        bed_category=lambda x: np.where(x['bed_type'] == 'Real Bed', 'bed', 'other'),
        weekly_diff_from_price=lambda x: np.where(
            (x['price'] - x['weekly_price'] / 7) == 0, 'NO', 'YES'),
        monthly_diff_from_price=lambda x: np.where(
            (x['price'] - x['monthly_price'] / 30) == 0, 'NO', 'YES'),
        property_category=lambda x: np.select(
            [
                x['property_type'].isin(['Apartment', 'Serviced apartment', 'Loft']),
                x['property_type'].isin(['Bed & Breakfast', 'Boutique hotel', 'Hostel']),
                x['property_type'].isin(['Townhouse', 'Condominium']),
                x['property_type'].isin(['Bungalow', 'House']),
            ],
            ['apartment', 'hotel', 'condo', 'house'],
            default='other'),
    )

    data_clean = data_clean.assign(
        # 1 if price_per_person above the median of its property_category
        ppp_ind=lambda x: np.where(
            x['price_per_person'] >
            x.groupby('property_category')['price_per_person']
             .transform('median'), 1, 0),
        charges_for_extra=lambda x: pd.Series(
            np.where(x['extra_people'] > 0, 'YES', 'NO')),
        host_acceptance=lambda x: pd.Series(np.select(
            [x['host_acceptance_rate'] == 100, x['host_acceptance_rate'] < 100],
            ['ALL', 'SOME'], default='MISSING')).astype('category'),
        has_min_nights=lambda x: np.where(x['minimum_nights'] > 1, 'YES', 'NO'),
        has_max_nights=lambda x: np.where(x['maximum_nights'] > 1, 'YES', 'NO'),
        # Rare markets (<300 listings) grouped into OTHER
        market=lambda x: np.where(
            (x['market'].isna()) |
            (x['market'].map(x['market'].value_counts()) < 300),
            'OTHER', x['market']),
        host_response=lambda x: pd.Series(np.select(
            [x['host_response_rate'] == 100, x['host_response_rate'] < 100],
            ['ALL', 'SOME'], default='MISSING')).astype('category'),
        host_response_level=lambda x: pd.Series(np.select(
            [
                x['host_response_time'] == 'within an hour',
                x['host_response_time'] == 'within a few hours',
                x['host_response_time'] == 'within a day',
                x['host_response_time'] == 'a few days or more',
            ],
            ['Instant', 'Fast', 'Moderate', 'Slow'],
            default='MISSING')).astype('category'),
    )

    data_clean['has_security_deposit'] = data_clean['security_deposit'].apply(
        lambda x: 'YES' if x > 0 else 'NO')

    # Host tenure and review-history durations (in years)
    today = pd.to_datetime('today')
    data_clean['host_since'] = pd.to_datetime(data_clean['host_since'],
                                              errors='coerce')
    data_clean['host_tenure_years'] = (
        (today - data_clean['host_since']).dt.days / 365).round(2).fillna(0)
    data_clean['host_since_missing'] = data_clean['host_since'].isna().astype(int)

    data_clean['first_review'] = pd.to_datetime(data_clean['first_review'],
                                                errors='coerce')
    data_clean['tenure_of_reviews'] = (
        (today - data_clean['first_review']).dt.days / 365).round(2).fillna(0)
    data_clean['first_review_missing'] = data_clean['first_review'].isna().astype(int)

    data_clean['host_is_verified'] = data_clean['host_verifications'].apply(
        _is_verified)

    data_clean['license'] = data_clean['license'].str.lower().fillna('missing')
    data_clean['has_hotel_license'] = data_clean['license'].apply(
        lambda x: 'NO' if x in ['missing', 'city registration pending',
                                'pending'] else 'YES')

    return data_clean


def _is_verified(value):
    """YES if host_verifications contains at least one verification method."""
    if pd.isna(value):
        return 'NO'
    try:
        items = [v.strip() for v in
                 value.strip('{}').replace('"', '').split(',') if v.strip()]
        return 'YES' if len(items) > 0 else 'NO'
    except Exception:
        return 'NO'


# ---------------------------------------------------------------------------
# 4. Amenities / features expansion
# ---------------------------------------------------------------------------

def expand_list_column(data_clean, column, missing_token):
    """Expand a comma-separated list column (amenities / features) into binary
    indicator columns via CountVectorizer. Returns (data_clean, indicator_df)."""
    data_clean = data_clean.copy()
    data_clean[column] = data_clean[column].fillna(missing_token)
    vectorizer = CountVectorizer(tokenizer=lambda x: x.lower().split(','))
    dtm = vectorizer.fit_transform(data_clean[column])
    indicator_df = pd.DataFrame(dtm.toarray(),
                                columns=vectorizer.get_feature_names_out())
    data_clean = data_clean.reset_index(drop=True)
    indicator_df = indicator_df.reset_index(drop=True)
    data_clean = pd.concat([data_clean, indicator_df], axis=1)
    return data_clean, indicator_df


def expand_amenities(data_clean):
    """Binary indicators for each amenity + an amenities_count feature."""
    data_clean, amenities_df = expand_list_column(
        data_clean, 'amenities', 'Missing_amenities')
    data_clean['amenities_count'] = amenities_df.sum(axis=1)
    return data_clean, amenities_df


def expand_features(data_clean):
    """Binary indicators for each entry of the `features` column."""
    return expand_list_column(data_clean, 'features', 'Missing_features')


# ---------------------------------------------------------------------------
# 5. Zipcode imputation + 6. geo clustering
# ---------------------------------------------------------------------------

def impute_zipcodes_knn(data_clean, n_neighbors=5):
    """Fill missing zipcodes with a KNN classifier on latitude/longitude."""
    data_clean = data_clean.copy()
    data_clean['zipcode'] = data_clean['zipcode'].replace(
        ['nan', 'None', ''], pd.NA)
    known = data_clean[data_clean['zipcode'].notna()]
    missing = data_clean[data_clean['zipcode'].isna()]
    if len(missing) > 0:
        knn = KNeighborsClassifier(n_neighbors=n_neighbors)
        knn.fit(known[['latitude', 'longitude']], known['zipcode'])
        data_clean.loc[missing.index, 'zipcode'] = knn.predict(
            missing[['latitude', 'longitude']])
    data_clean['zipcode'] = data_clean['zipcode'].astype(str)
    return data_clean


def add_location_clusters(data_clean, n_clusters=60, random_state=42):
    """Label-encode + scale geo features, then KMeans-cluster locations.

    K=60 was chosen with the elbow method over K in [30, 100].
    """
    data_clean = data_clean.copy()
    encoders = {c: LabelEncoder() for c in
                ['state', 'smart_location', 'jurisdiction_names', 'zipcode']}
    data_clean['state_encoded'] = encoders['state'].fit_transform(
        data_clean['state'])
    data_clean['smart_location_encoded'] = encoders['smart_location'].fit_transform(
        data_clean['smart_location'].fillna('missing'))
    data_clean['jurisdiction_encoded'] = encoders['jurisdiction_names'].fit_transform(
        data_clean['jurisdiction_names'].fillna('missing'))
    data_clean['zipcode_encoded'] = encoders['zipcode'].fit_transform(
        data_clean['zipcode'])

    geo_features = data_clean[['latitude', 'longitude', 'state_encoded',
                               'zipcode_encoded', 'smart_location_encoded',
                               'jurisdiction_encoded']]
    geo_scaled = StandardScaler().fit_transform(geo_features)

    kmeans = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    data_clean['location_cluster_2'] = kmeans.fit_predict(geo_scaled)
    return data_clean


# ---------------------------------------------------------------------------
# 7. Model matrix + 8. splits
# ---------------------------------------------------------------------------

def build_model_matrix(data_clean):
    """Drop raw text/location/leaky columns, one-hot encode categoricals, and
    split back into train_clean / test_clean by the is_train flag."""
    dtm = data_clean.copy()
    dtm = dtm.drop(columns=[c for c in COLS_TO_DROP if c in dtm.columns])

    categorical_cols = dtm.select_dtypes(include=['object', 'category']).columns
    dtm[categorical_cols] = dtm[categorical_cols].astype('category')
    numeric_cols = dtm.select_dtypes(include=['float64']).columns
    dtm[numeric_cols] = dtm[numeric_cols].astype('float32')

    categorical_cols = [c for c in categorical_cols
                        if c in dtm.columns and c != 'is_train']
    dtm = pd.get_dummies(dtm, columns=categorical_cols, drop_first=True)
    assert dtm.isnull().sum().sum() == 0, 'There are still missing values!'

    train_clean = dtm[dtm['is_train'] == 1].drop(columns=['is_train'])
    test_clean = dtm[dtm['is_train'] == 0].drop(columns=['is_train'])
    return train_clean, test_clean


def split_train_val_heldout(train_clean, y, heldout_size=0.05, val_size=0.2,
                            random_state=RANDOM_STATE):
    """Stratified nested split: 5% held-out for generalization estimates,
    then 80/20 train/validation on the remainder.

    Returns X_train, X_val, X_heldout, y_train, y_val, y_heldout.
    """
    X = train_clean.reset_index(drop=True)
    Y = y.reset_index(drop=True)
    assert len(X) == len(Y), 'Mismatch in length between X and Y'
    assert Y.isnull().sum() == 0, 'Y contains missing values'

    X_temp, X_heldout, y_temp, y_heldout = train_test_split(
        X, Y, test_size=heldout_size, random_state=random_state, stratify=Y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state,
        stratify=y_temp)
    return X_train, X_val, X_heldout, y_train, y_val, y_heldout
