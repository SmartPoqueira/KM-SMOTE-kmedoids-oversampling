"""
Dataset loaders for the 12 datasets evaluated in the KM-SMOTE paper.

Each loader returns (X, y) as numpy arrays, preprocessed and ready for ML:
  - Missing values: median imputation (numeric), mode imputation (categorical)
  - Scaling: StandardScaler on numeric features
  - Encoding: OrdinalEncoder for categorical features, LabelEncoder for labels

Datasets are loaded either:
  - Automatically from the UCI ML Repository via `ucimlrepo`.
  - From local files placed in the `datasets/` directory.
    See datasets/README.md for download instructions.
"""

import os
import warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

# ──────────────────────────────────────────────────────────────────────
# Download URLs for datasets that require manual download
# ──────────────────────────────────────────────────────────────────────
DOWNLOAD_URLS = {
    'smart_poqueira':  'https://doi.org/10.5281/zenodo.10828523',
    'arrhythmia':      'https://archive.ics.uci.edu/dataset/5/arrhythmia',
    'arcene':          'https://archive.ics.uci.edu/dataset/167/arcene',
    'leukemia':        'https://hastie.su.domains/CASI_files/DATA/leukemia.html',
    'human_activity':  'https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones',
}


def _require_file(path, dataset_key):
    """Raise a clear FileNotFoundError with the download URL if path is missing."""
    if not os.path.exists(path):
        url = DOWNLOAD_URLS.get(dataset_key, 'See datasets/README.md')
        raise FileNotFoundError(
            f"Required data file not found: {path}\n"
            f"  Please download the '{dataset_key}' dataset from:\n"
            f"  {url}\n"
            f"  and place it as described in datasets/README.md"
        )
    return path

# ──────────────────────────────────────────────────────────────────────
# Registry of all 12 datasets
# ──────────────────────────────────────────────────────────────────────
AVAILABLE_DATASETS = [
    "nhanes", "room_occupancy", "statlog_satellite", "gas_sensor",
    "students_performance", "smart_poqueira", "human_activity",
    "ionosphere", "arrhythmia", "toxicity", "arcene", "leukemia"
]


def load_dataset(dataset_name):
    """
    Load one of the 12 benchmark datasets.

    Parameters
    ----------
    dataset_name : str
        Name of the dataset (see AVAILABLE_DATASETS).

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    """
    loaders = {
        "nhanes":               _load_nhanes,
        "room_occupancy":       _load_room_occupancy,
        "statlog_satellite":    _load_statlog_satellite,
        "gas_sensor":           _load_gas_sensor,
        "students_performance": _load_students_performance,
        "smart_poqueira":       _load_smart_poqueira,
        "human_activity":       _load_human_activity,
        "ionosphere":           _load_ionosphere,
        "arrhythmia":           _load_arrhythmia,
        "toxicity":             _load_toxicity,
        "arcene":               _load_arcene,
        "leukemia":             _load_leukemia,
    }
    if dataset_name not in loaders:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {AVAILABLE_DATASETS}"
        )
    return loaders[dataset_name]()


# ──────────────────────────────────────────────────────────────────────
# Shared preprocessing utilities
# ──────────────────────────────────────────────────────────────────────
def _preprocess(X_df, y_series):
    """
    Apply standard preprocessing pipeline:
    - Impute + scale numeric columns (StandardScaler)
    - Impute + encode categorical columns (OrdinalEncoder)
    - Encode labels (LabelEncoder)

    Returns (X: np.ndarray, y: np.ndarray).
    """
    cat_cols = X_df.select_dtypes(include=['object', 'category']).columns.tolist()
    num_cols = X_df.select_dtypes(exclude=['object', 'category']).columns.tolist()

    # Drop columns that are entirely NaN
    all_nan = X_df[num_cols].isna().all()
    drop_cols = all_nan[all_nan].index.tolist()
    if drop_cols:
        X_df = X_df.drop(columns=drop_cols)
        num_cols = [c for c in num_cols if c not in drop_cols]

    transformers = []
    if num_cols:
        num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ])
        transformers.append(('num', num_pipeline, num_cols))

    if cat_cols:
        cat_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value',
                                       unknown_value=-1)),
        ])
        transformers.append(('cat', cat_pipeline, cat_cols))

    if not transformers:
        X = X_df.values.astype(float)
    else:
        ct = ColumnTransformer(transformers)
        X = ct.fit_transform(X_df)

    le = LabelEncoder()
    y = le.fit_transform(y_series)

    return X.astype(float), y


# ──────────────────────────────────────────────────────────────────────
# Individual dataset loaders
# ──────────────────────────────────────────────────────────────────────

# ----- 1. NHANES (UCI id=887) -----
def _load_nhanes():
    """Health and nutrition survey data. 6287 samples, 7 features, 2 classes."""
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=887)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    df = pd.concat([X, y], axis=1)
    return _preprocess(df[X.columns], df['target'])


# ----- 2. Room Occupancy Estimation (UCI id=864) -----
def _load_room_occupancy():
    """Indoor environmental sensors. 10129 samples, 18 features, 4 classes."""
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=864)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    return _preprocess(X, y)


# ----- 3. Statlog Landsat Satellite (UCI id=146) -----
def _load_statlog_satellite():
    """Multi-spectral satellite imagery. 6435 samples, 36 features, 6 classes."""
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=146)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    return _preprocess(X, y)


# ----- 4. Gas Sensor Array Drift (UCI id=270) -----
def _load_gas_sensor():
    """
    Drift noise from 16 metal-oxide gas sensors.
    13910 samples, 128 features, 6 classes.

    NOTE: The UCI repo stores the label in the index and the first feature
    in the target column. We apply the same fix as the original 2025 code.
    """
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=270)
    X_from_repo = dataset.data.features
    y_df_from_repo = dataset.data.targets

    # Extract label from index (format: 'classId;concentration')
    try:
        y_labels = [int(str(i).split(';')[0]) for i in y_df_from_repo.index]
        y = pd.Series(y_labels, name='label')
    except (ValueError, IndexError):
        y = y_df_from_repo.iloc[:, 0]
        y = pd.Series(y, name='label')

    # Extract first feature from target column (format: 'featureIdx:value')
    try:
        feat1_vals = [float(str(v).split(':')[1]) for v in y_df_from_repo.iloc[:, 0]]
        feat1_df = pd.DataFrame(feat1_vals, columns=['Feature_1'])
    except (ValueError, IndexError):
        feat1_df = pd.DataFrame()

    X_from_repo = X_from_repo.reset_index(drop=True)
    if not feat1_df.empty:
        feat1_df = feat1_df.reset_index(drop=True)
        X = pd.concat([feat1_df, X_from_repo], axis=1)
    else:
        X = X_from_repo

    return _preprocess(X, y)


# ----- 5. Students' Performance (UCI id=697) -----
def _load_students_performance():
    """Predicting dropout and academic success. 649 samples, 30 features, 2 classes."""
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=697)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    return _preprocess(X, y)


# ----- 6. Smart Poqueira (local CSV) -----
def _load_smart_poqueira():
    """
    Traffic data from LPR cameras in Alpujarra.
    525 samples, 25 features, 3 classes.
    """
    path = _require_file(os.path.join(DATA_DIR, 'smart_poqueira.csv'), 'smart_poqueira')
    df = pd.read_csv(path)

    # 25 feature columns from the paper (Table 1)
    feature_cols = [
        'avg_gross_income', 'population', 'km_to_POQ', 'avg_nights', 'std_nights',
        'avg_holiday', 'std_holiday', 'avg_workday', 'std_workday', 'avg_high_season',
        'std_high_season', 'avg_low_season', 'std_low_season', 'total_distance',
        'total_holiday', 'total_workday', 'total_high_season', 'total_low_season',
        'entry_in_high_season', 'entry_in_holiday', 'nights', 'fidelity',
        'visits_dif_weeks', 'visits_dif_months', 'total_entries',
    ]
    X_df = df[feature_cols]
    y = df['label']
    return _preprocess(X_df, y)


# ----- 7. Human Activity Recognition (local files) -----
def _load_human_activity():
    """
    Smartphone accelerometer + gyroscope data.
    10299 samples (train+test merged), 561 features, 6 classes.
    """
    har_dir = os.path.join(DATA_DIR, 'UCI HAR Dataset')
    _require_file(os.path.join(har_dir, 'features.txt'), 'human_activity')

    # Load feature names
    features_df = pd.read_csv(
        os.path.join(har_dir, 'features.txt'),
        sep=r'\s+', header=None, engine='python'
    )
    feat_names = features_df.iloc[:, 1].tolist()

    # Deduplicate feature names
    seen = {}
    for i, name in enumerate(feat_names):
        if name in seen:
            seen[name] += 1
            feat_names[i] = f"{name}_{seen[name]}"
        else:
            seen[name] = 0

    # Load train
    X_train = pd.read_csv(
        os.path.join(har_dir, 'train', 'X_train.txt'),
        sep=r'\s+', header=None, names=feat_names, engine='python'
    )
    y_train = pd.read_csv(
        os.path.join(har_dir, 'train', 'y_train.txt'),
        sep=r'\s+', header=None, engine='python'
    ).iloc[:, 0]

    # Load test
    X_test = pd.read_csv(
        os.path.join(har_dir, 'test', 'X_test.txt'),
        sep=r'\s+', header=None, names=feat_names, engine='python'
    )
    y_test = pd.read_csv(
        os.path.join(har_dir, 'test', 'y_test.txt'),
        sep=r'\s+', header=None, engine='python'
    ).iloc[:, 0]

    # Merge
    X = pd.concat([X_train, X_test], ignore_index=True)
    y = pd.concat([y_train, y_test], ignore_index=True)
    y = pd.Series(y, name='Activity')

    return _preprocess(X, y)


# ----- 8. Ionosphere (UCI id=52) -----
def _load_ionosphere():
    """Radar data for ionosphere structure. 351 samples, 34 features, 2 classes."""
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=52)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    return _preprocess(X, y)


# ----- 9. Arrhythmia (local file) -----
def _load_arrhythmia():
    """
    Electrocardiographic recordings. 452 samples, 279 features, 2 classes.
    Binarized: class 1 = normal (0), rest = arrhythmia (1).
    """
    path = _require_file(os.path.join(DATA_DIR, 'arrhythmia', 'arrhythmia.data'), 'arrhythmia')
    df = pd.read_csv(path, header=None, na_values='?')
    n_feats = df.shape[1] - 1
    feat_cols = [f"feature_{i}" for i in range(n_feats)]
    df.columns = feat_cols + ['label']

    # Binarize: class 1 → 0 (normal), rest → 1 (arrhythmia)
    df['label'] = df['label'].apply(lambda x: 0 if x == 1 else 1)

    return _preprocess(df[feat_cols], df['label'])


# ----- 10. Toxicity (UCI id=728) -----
def _load_toxicity():
    """
    Molecular descriptors of small molecules.
    171 samples, 1203 features, 2 classes.
    """
    from ucimlrepo import fetch_ucirepo
    dataset = fetch_ucirepo(id=728)
    X = dataset.data.features
    y_raw = dataset.data.targets
    y = y_raw.iloc[:, 0] if isinstance(y_raw, pd.DataFrame) else y_raw
    y = pd.Series(y, name='target')
    return _preprocess(X, y)


# ----- 11. Arcene (local files) -----
def _load_arcene():
    """
    Proteomic mass-spectrometry data.
    200 samples (train 100 + validation 100), 10000 features, 2 classes.
    """
    arcene_dir = os.path.join(DATA_DIR, 'arcene', 'ARCENE')
    _require_file(os.path.join(arcene_dir, 'arcene_train.data'), 'arcene')

    # Load train
    X_train = np.loadtxt(os.path.join(arcene_dir, 'arcene_train.data'))
    y_train = np.loadtxt(os.path.join(arcene_dir, 'arcene_train.labels'), dtype=int)

    # Load validation (used as additional data, consistent with paper's 200 samples)
    X_valid = np.loadtxt(os.path.join(arcene_dir, 'arcene_valid.data'))
    y_valid = np.loadtxt(os.path.join(arcene_dir, 'arcene_valid.labels'), dtype=int)

    X = np.vstack([X_train, X_valid])
    y = np.concatenate([y_train, y_valid])

    # Labels are -1/1; convert to 0/1
    y = ((y + 1) // 2).astype(int)

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X.astype(float), y


# ----- 12. Leukemia (local CSV) -----
def _load_leukemia():
    """
    Gene expression microarray data: ALL vs AML.
    72 samples, 7128 features, 2 classes.

    The CSV is transposed: rows = genes, columns = samples.
    First row contains labels (ALL/AML).
    """
    path = _require_file(os.path.join(DATA_DIR, 'leukemia_big.csv'), 'leukemia')
    df = pd.read_csv(path, header=None)

    # First row is labels (ALL/AML for each column = sample)
    labels_row = df.iloc[0].values
    le = LabelEncoder()
    y = le.fit_transform(labels_row)

    # Rest of the rows are gene expression features; transpose to (samples, genes)
    X = df.iloc[1:].values.astype(float).T

    # Scale
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, y
