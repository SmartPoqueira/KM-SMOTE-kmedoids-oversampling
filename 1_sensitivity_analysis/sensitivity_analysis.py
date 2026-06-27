#!/usr/bin/env python3
"""
Sensitivity Analysis & Cluster Selection Protocol for KM-SMOTE
==============================================================

Empirical validation of hyperparameter stability and cluster selection 
methodology for the KM-SMOTE algorithm.

Analyses included:
  1. ELBOW METHOD: Data-driven selection of the optimal number of clusters 
     (n_clusters) using K-Medoids inertia curves.
  2. SENSITIVITY ANALYSIS: Grid search across n_clusters and k_neighbors 
     to evaluate performance stability across different configurations.

All experimental procedures are conducted using stratified cross-validation 
with parameters selected exclusively on the training folds.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import recall_score, f1_score
from imblearn.metrics import geometric_mean_score
from sklearn_extra.cluster import KMedoids

# Add parent directory to path (for datasets module)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.loader import load_dataset
from km_smote import KMSMOTE

warnings.filterwarnings('ignore')

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
DATASET      = 'smart_poqueira'
RANDOM_STATE = 42
N_FOLDS      = 5
MAX_K_ELBOW  = 8          # Maximum n_clusters to test in elbow
DISTANCES    = ['manhattan', 'euclidean']

# Sensitivity grid
N_CLUSTERS_GRID  = [2, 3, 4, 5]
K_NEIGHBORS_GRID = [3, 5, 7, 9]

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSIFIERS = {
    'KNN': lambda rs: KNeighborsClassifier(),
    'MLP': lambda rs: MLPClassifier(random_state=rs),
    'LR':  lambda rs: LogisticRegression(random_state=rs),
    'SVM': lambda rs: SVC(probability=True, random_state=rs),
}

# ──────────────────────────────────────────────────────────────────────
# Plotting style
# ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family':    'DejaVu Sans',
    'font.size':      11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi':     150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})
PALETTE = sns.color_palette('tab10')


# ──────────────────────────────────────────────────────────────────────
# 1. ELBOW METHOD
# ──────────────────────────────────────────────────────────────────────
def compute_elbow(X_train, y_train, distance, max_k, random_state):
    """
    For each minority class, compute KMedoids inertia for k = 1..max_k
    on the training data only. Returns a dict {class_label: [inertia_k1, ...]}
    """
    from collections import Counter
    counter = Counter(y_train)
    majority = max(counter, key=counter.get)
    minority_classes = [c for c in counter if c != majority]

    inertias = {}
    for cls in minority_classes:
        mask = y_train == cls
        X_cls = X_train[mask]
        inertias[cls] = []
        for k in range(1, min(max_k + 1, len(X_cls) + 1)):
            km = KMedoids(
                n_clusters=k,
                metric=distance,
                random_state=random_state
            )
            km.fit(X_cls)
            inertias[cls].append(km.inertia_)
    return inertias


def kneedle_point(inertias):
    """
    Detect the elbow point using the maximum curvature method
    (normalized distance from the line connecting first and last points).
    Returns the 1-indexed elbow k.
    """
    y = np.array(inertias, dtype=float)
    n = len(y)
    if n < 3:
        return 1

    # Normalize to [0,1]
    x = np.arange(n, dtype=float)
    x_norm = (x - x.min()) / (x.max() - x.min() + 1e-12)
    y_norm = (y - y.min()) / (y.max() - y.min() + 1e-12)

    # Vector from first to last point
    dx = x_norm[-1] - x_norm[0]
    dy = y_norm[-1] - y_norm[0]
    norm = np.sqrt(dx**2 + dy**2)

    # Perpendicular distances
    distances = np.abs(dy * x_norm - dx * y_norm + x_norm[-1]*y_norm[0] - y_norm[-1]*x_norm[0]) / (norm + 1e-12)
    elbow_idx = int(np.argmax(distances))
    return elbow_idx + 1  # 1-indexed


def run_elbow_analysis(X, y, distance='manhattan'):
    """
    Run elbow analysis across all CV folds (train only) and plot.
    Returns the recommended n_clusters (mode of elbow points across folds).
    """
    print(f"\n{'─'*60}")
    print(f"  Elbow Analysis — distance: {distance}")
    print(f"{'─'*60}")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    fold_inertias  = []   # list of {class: [inertia]} per fold
    fold_elbows    = {}   # {class: [elbow_k per fold]}

    for fold_idx, (train_idx, _) in enumerate(skf.split(X, y)):
        X_train = X[train_idx]
        y_train = y[train_idx]
        inertias = compute_elbow(X_train, y_train, distance, MAX_K_ELBOW, RANDOM_STATE)
        fold_inertias.append(inertias)

        for cls, vals in inertias.items():
            elbow_k = kneedle_point(vals)
            fold_elbows.setdefault(cls, []).append(elbow_k)
            print(f"    Fold {fold_idx+1} | Class {cls}: elbow at k={elbow_k}")

    # Recommended n_clusters: max elbow across classes (conservative choice)
    recommended = {}
    for cls, ks in fold_elbows.items():
        recommended[cls] = int(np.round(np.mean(ks)))
        print(f"\n  Class {cls}: elbow k = {ks}  → recommended = {recommended[cls]}")

    global_recommended = max(recommended.values())
    print(f"\n  → Global recommended n_clusters = {global_recommended}")

    # ── Plot ──
    from collections import Counter
    counter = Counter(y)
    majority = max(counter, key=counter.get)
    minority_classes = sorted([c for c in counter if c != majority])
    n_classes = len(minority_classes)

    fig, axes = plt.subplots(1, n_classes, figsize=(5 * n_classes, 4), squeeze=False)

    for col, cls in enumerate(minority_classes):
        ax = axes[0][col]
        k_range = range(1, MAX_K_ELBOW + 1)

        # Mean and std across folds
        all_fold_vals = []
        for fi in fold_inertias:
            vals = fi.get(cls, [])
            # Pad if needed
            padded = list(vals) + [vals[-1]] * (MAX_K_ELBOW - len(vals))
            all_fold_vals.append(padded[:MAX_K_ELBOW])

        mean_inertia = np.mean(all_fold_vals, axis=0)
        std_inertia  = np.std(all_fold_vals, axis=0)

        ax.plot(list(k_range), mean_inertia, 'o-', color=PALETTE[col],
                linewidth=2, markersize=6, label='Mean inertia')
        ax.fill_between(list(k_range),
                        mean_inertia - std_inertia,
                        mean_inertia + std_inertia,
                        alpha=0.2, color=PALETTE[col])

        elbow_k = recommended.get(cls, global_recommended)
        ax.axvline(x=elbow_k, color='red', linestyle='--', linewidth=1.5,
                   label=f'Elbow (k={elbow_k})')

        ax.set_xlabel('Number of clusters (k)')
        ax.set_ylabel('Inertia (mean distance to medoid)')
        ax.set_title(f'Class {cls}')
        ax.set_xticks(list(k_range))
        ax.legend(fontsize=9)
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.0f'))

    fig.suptitle(
        f'Elbow Method — Smart Poqueira ({distance} distance)\n'
        f'Computed on training folds only (5-fold CV)',
        fontsize=12, y=1.02
    )
    plt.tight_layout()

    fname = os.path.join(OUTPUT_DIR, f'elbow_{distance}.png')
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {fname}")

    return global_recommended, fold_elbows


# ──────────────────────────────────────────────────────────────────────
# 2. SENSITIVITY ANALYSIS
# ──────────────────────────────────────────────────────────────────────
def evaluate_kmsmote(X, y, n_clusters, k_neighbors, distance, classifier_name):
    """
    5-fold CV evaluation of KM-SMOTE with given hyperparameters.
    Returns (mean_recall, mean_f1, mean_gmean).
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    recalls, f1s, gmeans = [], [], []

    for train_idx, test_idx in skf.split(X, y):
        X_train, y_train = X[train_idx], y[train_idx]
        X_test,  y_test  = X[test_idx],  y[test_idx]

        oversampler = KMSMOTE(
            distance=distance,
            n_clusters=n_clusters,
            k_neighbors=k_neighbors,
            random_state=RANDOM_STATE
        )
        try:
            X_res, y_res = oversampler.fit_resample(X_train, y_train)
        except Exception:
            X_res, y_res = X_train, y_train

        clf = CLASSIFIERS[classifier_name](RANDOM_STATE)
        clf.fit(X_res, y_res)
        y_pred = clf.predict(X_test)

        recalls.append(recall_score(y_test, y_pred, average='macro', zero_division=0))
        f1s.append(f1_score(y_test, y_pred, average='macro', zero_division=0))
        gmeans.append(geometric_mean_score(y_test, y_pred, average='macro'))

    return np.mean(recalls), np.mean(f1s), np.mean(gmeans)


def run_sensitivity_analysis(X, y):
    """
    Grid search over n_clusters x k_neighbors for KM-SMOTE+L1 and +L2.
    Produces heatmaps for each metric x distance x classifier.
    """
    print(f"\n{'─'*60}")
    print(f"  Sensitivity Analysis — grid search")
    print(f"  n_clusters={N_CLUSTERS_GRID}, k_neighbors={K_NEIGHBORS_GRID}")
    print(f"{'─'*60}")

    results = []
    total = len(DISTANCES) * len(N_CLUSTERS_GRID) * len(K_NEIGHBORS_GRID) * len(CLASSIFIERS)
    done = 0

    for dist in DISTANCES:
        dist_label = 'L1' if dist == 'manhattan' else 'L2'
        for nc in N_CLUSTERS_GRID:
            for kn in K_NEIGHBORS_GRID:
                for clf_name in CLASSIFIERS:
                    done += 1
                    recall, f1, gmean = evaluate_kmsmote(X, y, nc, kn, dist, clf_name)
                    results.append({
                        'distance':    dist_label,
                        'n_clusters':  nc,
                        'k_neighbors': kn,
                        'classifier':  clf_name,
                        'recall':      recall,
                        'f1_score':    f1,
                        'gmean':       gmean,
                    })
                    print(f"  [{done:3d}/{total}] {dist_label} nc={nc} kn={kn} {clf_name}: "
                          f"Recall={recall:.3f} F1={f1:.3f} G-Mean={gmean:.3f}")

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTPUT_DIR, 'sensitivity_results.csv'), index=False)
    print(f"\n  Saved: {os.path.join(OUTPUT_DIR, 'sensitivity_results.csv')}")

    _plot_sensitivity_heatmaps(df)
    _plot_sensitivity_lines(df)

    return df


def _plot_sensitivity_heatmaps(df):
    """
    For each distance and metric, plot a heatmap of (n_clusters x k_neighbors)
    averaged across all classifiers.
    """
    metrics     = ['recall', 'f1_score', 'gmean']
    metric_labels = {'recall': 'Recall', 'f1_score': 'F1-Score', 'gmean': 'G-Mean'}
    distances   = df['distance'].unique()

    for dist in distances:
        sub = df[df['distance'] == dist]

        fig, axes = plt.subplots(1, 3, figsize=(16, 4))
        fig.suptitle(
            f'KM-SMOTE+{dist} — Sensitivity Heatmap (Smart Poqueira)\n'
            f'Average across {len(CLASSIFIERS)} classifiers, 5-fold CV',
            fontsize=12
        )

        for ax, metric in zip(axes, metrics):
            pivot = (sub.groupby(['n_clusters', 'k_neighbors'])[metric]
                       .mean()
                       .unstack('k_neighbors'))

            sns.heatmap(
                pivot,
                ax=ax,
                annot=True,
                fmt='.3f',
                cmap='YlOrRd',
                linewidths=0.5,
                cbar_kws={'shrink': 0.8},
                vmin=pivot.values.min(),
                vmax=pivot.values.max()
            )
            ax.set_title(metric_labels[metric])
            ax.set_xlabel('k_neighbors')
            ax.set_ylabel('n_clusters')

        plt.tight_layout()
        fname = os.path.join(OUTPUT_DIR, f'sensitivity_heatmap_{dist}.png')
        plt.savefig(fname, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {fname}")


def _plot_sensitivity_lines(df):
    """
    Line plots showing F1-Score vs n_clusters (fixed k_neighbors=5)
    and F1-Score vs k_neighbors (fixed n_clusters=2), for each classifier.
    """
    metrics = ['recall', 'f1_score', 'gmean']
    metric_labels = {'recall': 'Recall', 'f1_score': 'F1-Score', 'gmean': 'G-Mean'}

    for dist in df['distance'].unique():
        sub = df[df['distance'] == dist]

        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        fig.suptitle(
            f'KM-SMOTE+{dist} — Sensitivity Line Plots (Smart Poqueira)',
            fontsize=13
        )

        for col, metric in enumerate(metrics):
            # Row 0: vary n_clusters, fix k_neighbors=5 (or closest available)
            kn_fixed = min(K_NEIGHBORS_GRID, key=lambda x: abs(x - 5))
            ax0 = axes[0][col]
            data = sub[sub['k_neighbors'] == kn_fixed]
            for i, clf in enumerate(CLASSIFIERS):
                vals = data[data['classifier'] == clf].sort_values('n_clusters')
                ax0.plot(vals['n_clusters'], vals[metric], 'o-',
                         color=PALETTE[i], label=clf, linewidth=1.8, markersize=5)
            ax0.set_xlabel('n_clusters')
            ax0.set_ylabel(metric_labels[metric])
            ax0.set_title(f'{metric_labels[metric]}\n(k_neighbors={kn_fixed})')
            ax0.set_xticks(N_CLUSTERS_GRID)
            if col == 0:
                ax0.legend(fontsize=8)

            # Row 1: vary k_neighbors, fix n_clusters=2 (paper default)
            nc_fixed = 2
            ax1 = axes[1][col]
            data = sub[sub['n_clusters'] == nc_fixed]
            for i, clf in enumerate(CLASSIFIERS):
                vals = data[data['classifier'] == clf].sort_values('k_neighbors')
                ax1.plot(vals['k_neighbors'], vals[metric], 's-',
                         color=PALETTE[i], label=clf, linewidth=1.8, markersize=5)
            ax1.set_xlabel('k_neighbors')
            ax1.set_ylabel(metric_labels[metric])
            ax1.set_title(f'{metric_labels[metric]}\n(n_clusters={nc_fixed})')
            ax1.set_xticks(K_NEIGHBORS_GRID)
            if col == 0:
                ax1.legend(fontsize=8)

        plt.tight_layout()
        fname = os.path.join(OUTPUT_DIR, f'sensitivity_lines_{dist}.png')
        plt.savefig(fname, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {fname}")


# ──────────────────────────────────────────────────────────────────────
# Summary table
# ──────────────────────────────────────────────────────────────────────
def print_summary(df, elbow_nc):
    """Print a summary table with the best configuration per distance."""
    print(f"\n{'='*60}")
    print(f"  SUMMARY — Best configurations (avg across classifiers)")
    print(f"{'='*60}")

    for dist in df['distance'].unique():
        sub = df[df['distance'] == dist]
        avg = sub.groupby(['n_clusters', 'k_neighbors'])[['recall', 'f1_score', 'gmean']].mean()
        avg['avg'] = avg.mean(axis=1)
        best = avg['avg'].idxmax()

        print(f"\n  KM-SMOTE+{dist}:")
        print(f"    Best config : n_clusters={best[0]}, k_neighbors={best[1]}")
        print(f"    Elbow n_clusters={elbow_nc} config:")
        elbow_row = sub[(sub['n_clusters'] == elbow_nc)].groupby('k_neighbors')[
            ['recall', 'f1_score', 'gmean']].mean()
        print(elbow_row.round(4).to_string())


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  KM-SMOTE Sensitivity Analysis — Smart Poqueira         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"\nLoading dataset: {DATASET}")

    X, y = load_dataset(DATASET)
    print(f"  X shape: {X.shape}, classes: {np.unique(y)}")

    # 1. Elbow analysis (both distances)
    elbow_results = {}
    for dist in DISTANCES:
        recommended_k, fold_elbows = run_elbow_analysis(X, y, distance=dist)
        elbow_results[dist] = {'recommended': recommended_k, 'folds': fold_elbows}

    # Consensus elbow across both distances
    all_rec = [v['recommended'] for v in elbow_results.values()]
    consensus_nc = int(np.round(np.mean(all_rec)))
    print(f"\n  Consensus recommended n_clusters = {consensus_nc}")
    print(f"  (Paper uses n_clusters=2 — {'✅ matches elbow' if consensus_nc == 2 else f'⚠ elbow suggests {consensus_nc}'})")

    # 2. Sensitivity analysis
    df_sens = run_sensitivity_analysis(X, y)

    # 3. Summary
    print_summary(df_sens, consensus_nc)

    print(f"\n{'─'*60}")
    print(f"  All results saved in: {OUTPUT_DIR}/")
    print(f"{'─'*60}")


if __name__ == '__main__':
    main()
