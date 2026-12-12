"""All fitted preprocessing uses training rows only; target and row IDs never become features."""
import hashlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import CATEGORICAL, DURATIONS, NUMERIC

def load_data(path):
    raw = pd.read_csv(path)
    required = NUMERIC + CATEGORICAL + ['Revenue']
    missing = sorted(set(required) - set(raw.columns))
    if missing: raise ValueError(f'Missing columns: {missing}')
    df = raw[required].copy()
    for col in NUMERIC:
        df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    mapping = {'true': 1, 'false': 0, '1': 1, '0': 0, '1.0': 1, '0.0': 0}
    df['Revenue'] = df['Revenue'].astype('string').str.strip().str.lower().map(mapping)
    for col in CATEGORICAL:
        df[col] = df[col].astype('string').str.strip().replace('', pd.NA)
        df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    report = {'rows_before': len(raw), 'rows_after': len(df), 'features_before': len(raw.columns)-1,
              'features_after': len(required)-1, 'missing_cells': int(df.isna().sum().sum()),
              'source_sha256': hashlib.sha256(open(path, 'rb').read()).hexdigest()}
    return df, report

def clean_split(df, settings):
    valid = df.Revenue.notna() & ~df[NUMERIC].lt(0).any(axis=1)
    for col in ['BounceRates', 'ExitRates', 'SpecialDay']:
        valid &= df[col].isna() | df[col].between(0, 1)
    valid_df = df.loc[valid].copy()
    duplicates = int(valid_df.duplicated().sum())
    clean = valid_df.drop_duplicates().copy()
    clean['Revenue'] = clean.Revenue.astype(int)
    if len(clean) < 50 or clean.Revenue.value_counts().min() < 5 or clean.Revenue.nunique() != 2:
        raise ValueError('Need at least 50 valid rows and 5 examples of each class.')
    train, test = train_test_split(clean, test_size=settings.test_size, random_state=settings.seed,
                                   stratify=clean.Revenue)
    train, test = train.sort_index(), test.sort_index()
    report = {'rows_before': len(df), 'invalid_removed': int((~valid).sum()),
              'duplicates_removed': duplicates, 'rows_after': len(clean),
              'train_rows': len(train), 'test_rows': len(test), 'seed': settings.seed,
              'train_positive': int(train.Revenue.sum()), 'test_positive': int(test.Revenue.sum()),
              'split_sha256': hashlib.sha256(str((train.index.tolist(), test.index.tolist())).encode()).hexdigest()}
    return train, test, report

def subset_train(train, fraction, seed):
    """Nested, stratified subsets, shared by every algorithm and outlier variant."""
    if fraction == 1: return train.copy()
    rng = np.random.default_rng(seed)
    selected = []
    for _, group in train.groupby('Revenue', sort=True):
        indices = rng.permutation(group.index.to_numpy())
        selected.extend(indices[:max(2, int(round(len(indices)*fraction)))])
    return train.loc[sorted(selected)].copy()

def representation(frame):
    X = frame.drop(columns='Revenue').copy()
    X['TotalDuration'] = X[DURATIONS].sum(axis=1, min_count=1)
    X['TotalPages'] = X[['Administrative', 'Informational', 'ProductRelated']].sum(axis=1, min_count=1)
    return X

def build_features(train, test):
    numeric = NUMERIC + ['TotalDuration', 'TotalPages']
    transformer = ColumnTransformer([
        ('numeric', Pipeline([('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
                              ('scale', StandardScaler())]), numeric),
        ('category', Pipeline([('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
                               ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), CATEGORICAL)
    ], remainder='drop')
    X_train = transformer.fit_transform(representation(train))
    X_test = transformer.transform(representation(test))
    report = {'raw_features': len(NUMERIC+CATEGORICAL), 'engineered_features': 2,
              'encoded_features': X_train.shape[1], 'representation': 'scaled numeric + one-hot categorical',
              'train_rows': len(train), 'test_rows': len(test),
              'fit_scope': 'training only', 'feature_names': transformer.get_feature_names_out().tolist()}
    return X_train, X_test, transformer, report

def detect_outliers(train, quantile=.99):
    duration = train[DURATIONS].sum(axis=1, min_count=1)
    cutoff = float(duration.quantile(quantile))
    mask = duration.gt(cutoff)
    return mask, {'method': 'training-only total-duration upper quantile', 'quantile': quantile,
                  'duration_cutoff_seconds': cutoff, 'outliers_found': int(mask.sum()),
                  'training_rows': len(train), 'test_rows_removed': 0,
                  'outlier_positive': int(train.loc[mask, 'Revenue'].sum())}
