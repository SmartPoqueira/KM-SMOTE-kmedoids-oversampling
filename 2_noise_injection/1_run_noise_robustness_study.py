#!/usr/bin/env python3
"""
Noise Injection Robustness Study for KM-SMOTE
==============================================

Experimental protocol to evaluate algorithm robustness against label noise.
Controlled noise levels are injected into the training data to observe the 
performance degradation of different oversampling methods.

Protocol:
  1. Dataset: Students' Performance (clean baseline).
  2. Noise Injection: Random label flips at levels $\rho \in \{0\%, 5\%, 10\%, 20\%\}$.
  3. Evaluation: 5-fold Stratified Cross-Validation.
  4. Metrics: Recall, F1-Score, and G-Mean on the clean test folds.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import recall_score, f1_score
from imblearn.metrics import geometric_mean_score
from imblearn.over_sampling import SMOTE, KMeansSMOTE
from imblearn.combine import SMOTEENN

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.loader import load_dataset
from km_smote import KMSMOTE

warnings.filterwarnings('ignore')

DATASET      = 'students_performance'
RANDOM_STATE = 42
N_FOLDS      = 5
N_CLUSTERS   = 2
K_NEIGHBORS  = 5

NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSIFIERS = {
    'KNN': lambda rs: KNeighborsClassifier(),
    'MLP': lambda rs: MLPClassifier(random_state=rs),
    'LR':  lambda rs: LogisticRegression(random_state=rs),
    'SVM': lambda rs: SVC(probability=True, random_state=rs),
}

def _get_oversamplers(random_state):
    methods = {
        'None':          None,
        'SMOTE':         SMOTE(random_state=random_state),
        'SMOTE-ENN':     SMOTEENN(random_state=random_state),
        'KMeans-SMOTE':  KMeansSMOTE(random_state=random_state, cluster_balance_threshold=0.01),
        'KM-SMOTE+L1':   KMSMOTE(n_clusters=N_CLUSTERS, k_neighbors=K_NEIGHBORS,
                                 distance='manhattan', random_state=random_state),
        'KM-SMOTE+L2':   KMSMOTE(n_clusters=N_CLUSTERS, k_neighbors=K_NEIGHBORS,
                                 distance='euclidean', random_state=random_state),
    }
    try:
        import smote_variants as sv
        methods['CURE-SMOTE'] = sv.CURE_SMOTE(random_state=random_state)
    except ImportError:
        pass
    return methods

plt.rcParams.update({
    'font.family':    'DejaVu Sans',
    'font.size':      11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi':     150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

METHOD_COLORS = {
    'None': 'k', 'SMOTE': 'b', 'SMOTE-ENN': 'r', 'KMeans-SMOTE': 'brown',
    'CURE-SMOTE': 'orange', 'KM-SMOTE+L1': 'g', 'KM-SMOTE+L2': 'purple',
}

def inject_label_noise(y, noise_level, random_state):
    """Implementation of random label noise injection."""
    rng = np.random.RandomState(random_state)
    y_noisy = y.copy()
    classes = np.unique(y)
    n = len(y)
    if noise_level <= 0 or len(classes) < 2:
        return y_noisy, 0
    flip_mask = rng.random(n) < noise_level
    for i in np.where(flip_mask)[0]:
        other_classes = classes[classes != y[i]]
        y_noisy[i] = rng.choice(other_classes)
    return y_noisy, np.sum(flip_mask)

def evaluate(X, y, noise_level, method_name, oversampler, classifier_name):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    recalls, f1s, gmeans = [], [], []
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, y_train_clean = X[train_idx], y[train_idx]
        X_test,  y_test        = X[test_idx],  y[test_idx]
        y_train, _ = inject_label_noise(y_train_clean, noise_level, RANDOM_STATE + fold_idx)
        if oversampler is not None:
            try:
                X_res, y_res = oversampler.fit_resample(X_train, y_train)
            except Exception:
                X_res, y_res = X_train, y_train
        else:
            X_res, y_res = X_train, y_train
        clf = CLASSIFIERS[classifier_name](RANDOM_STATE)
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test)
        recalls.append(recall_score(y_test, y_pred, average='macro', zero_division=0))
        f1s.append(f1_score(y_test, y_pred, average='macro', zero_division=0))
        gmeans.append(geometric_mean_score(y_test, y_pred, average='macro'))
    return (np.mean(recalls), np.mean(f1s), np.mean(gmeans),
            np.std(recalls),  np.std(f1s),  np.std(gmeans))

def main():
    print(f"Noise Robustness Analysis - Dataset: {DATASET}")
    X, y = load_dataset(DATASET)
    oversamplers = _get_oversamplers(RANDOM_STATE)
    results = []
    for noise_level in NOISE_LEVELS:
        print(f"  Processing noise level: {noise_level*100:.0f}%")
        for method_name, oversampler in oversamplers.items():
            for clf_name in CLASSIFIERS:
                recall, f1, gmean, r_std, f1_std, g_std = evaluate(
                    X, y, noise_level, method_name, oversampler, clf_name
                )
                results.append({
                    'noise_level': noise_level, 'method': method_name, 'classifier': clf_name,
                    'recall': recall, 'f1_score': f1, 'gmean': gmean,
                    'recall_std': r_std, 'f1_score_std': f1_std, 'gmean_std': g_std,
                })
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTPUT_DIR, 'noise_robustness_results.csv'), index=False)
    print(f"Results saved in: {OUTPUT_DIR}")

if __name__ == '__main__':
    main()
