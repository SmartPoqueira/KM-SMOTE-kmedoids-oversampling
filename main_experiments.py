
"""
KM-SMOTE Experiments — Main Entry Point
========================================

Reproduces the full experimental pipeline from the benchmarking study:
  "An oversampling algorithm to balance high-dimensional and noisy data"

Usage examples:
  # Run a single dataset
  python main_experiments.py --dataset ionosphere

  # Run all 12 datasets
  python main_experiments.py --dataset all

  # Custom parameters
  python main_experiments.py --dataset all --n_clusters 3 --k_neighbors 7

  # Run experiments + Wilcoxon statistical tests
  python main_experiments.py --dataset all --wilcoxon

  # Save results to a custom directory
  python main_experiments.py --dataset all --output_dir my_results
"""

import os
import sys
import time
import argparse
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict


from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import recall_score, f1_score
from imblearn.metrics import geometric_mean_score


from imblearn.over_sampling import SMOTE, KMeansSMOTE
from imblearn.combine import SMOTEENN
import smote_variants as sv


from km_smote import KMSMOTE
from datasets.loader import load_dataset, AVAILABLE_DATASETS

warnings.filterwarnings('ignore')
N_FOLDS = 5

CLASSIFIERS = {
    "KNN": lambda rs: KNeighborsClassifier(),
    "MLP": lambda rs: MLPClassifier(random_state=rs),
    "LR":  lambda rs: LogisticRegression(random_state=rs),
    "SVM": lambda rs: SVC(probability=True, random_state=rs),
}

METRICS = ["recall", "f1_score", "gmean"]


def build_oversampling_methods(n_clusters, k_neighbors, random_state):
    """
    Build the dictionary of 7 oversampling methods evaluated in the paper.

    Parameters
    ----------
    n_clusters : int
        Number of clusters for KMedoids-based methods.
    k_neighbors : int
        Number of neighbors for SMOTE-based methods.
    random_state : int
        Random seed.

    Returns
    -------
    dict : {method_name: oversampler_instance_or_None}
    """
    return {
        "None": None,
        "SMOTE": SMOTE(
            sampling_strategy='not majority',
            k_neighbors=min(k_neighbors, 5),
            random_state=random_state
        ),
        "SMOTE-ENN": SMOTEENN(
            sampling_strategy='not majority',
            random_state=random_state
        ),
        "KMeans-SMOTE": KMeansSMOTE(
            sampling_strategy='not majority',
            random_state=random_state
        ),
        "CURE-SMOTE": sv.CURE_SMOTE(random_state=random_state),
        "KM-SMOTE+L1": KMSMOTE(
            distance='manhattan',
            n_clusters=n_clusters,
            k_neighbors=k_neighbors,
            random_state=random_state
        ),
        "KM-SMOTE+L2": KMSMOTE(
            distance='euclidean',
            n_clusters=n_clusters,
            k_neighbors=k_neighbors,
            random_state=random_state
        ),
    }





def evaluate_classifier(clf, X_train, y_train, X_test, y_test):
    """Train classifier and return (recall, f1, gmean) using macro averaging."""
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    recall = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
    gmean = geometric_mean_score(y_test, y_pred, average='macro')

    return recall, f1, gmean


def run_experiment(dataset_name, n_clusters, k_neighbors, random_state):
    """
    Run the full experiment for one dataset.

    Pipeline:
      1. Load dataset
      2. 5-fold Stratified CV
      3. For each fold × 7 methods × 4 classifiers → compute 3 metrics
      4. Return averaged results as list of dicts

    Returns
    -------
    results : list[dict]
        Each entry: {dataset, method, classifier, recall, f1_score, gmean}
    """
    print(f"\n{'='*60}")
    print(f"  Dataset: {dataset_name}")
    print(f"  Params:  n_clusters={n_clusters}, k_neighbors={k_neighbors}")
    print(f"{'='*60}")


    t0 = time.time()
    X, y = load_dataset(dataset_name)
    print(f"  Loaded: {X.shape[0]} samples, {X.shape[1]} features, "
          f"{len(np.unique(y))} classes  ({time.time()-t0:.1f}s)")


    methods = build_oversampling_methods(n_clusters, k_neighbors, random_state)
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=random_state)



    fold_results = {
        method_name: {
            clf_name: {'recall': [], 'f1': [], 'gmean': []}
            for clf_name in CLASSIFIERS
        }
        for method_name in methods
    }

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train_fold, y_train_fold = X[train_idx], y[train_idx]
        X_test_fold, y_test_fold = X[test_idx], y[test_idx]

        for method_name, oversampler in methods.items():

            if oversampler is not None:
                try:
                    X_train, y_train = oversampler.fit_resample(
                        X_train_fold, y_train_fold
                    )
                except Exception as e:
                    print(f"    [WARN] {method_name} failed on fold {fold_idx+1}: {e}")

                    X_train, y_train = X_train_fold.copy(), y_train_fold.copy()
            else:
                X_train, y_train = X_train_fold.copy(), y_train_fold.copy()

            for clf_name, clf_factory in CLASSIFIERS.items():
                clf = clf_factory(random_state)
                try:
                    recall, f1, gmean = evaluate_classifier(
                        clf, X_train, y_train, X_test_fold, y_test_fold
                    )
                except Exception as e:
                    print(f"    [WARN] {clf_name} failed: {e}")
                    recall, f1, gmean = 0.0, 0.0, 0.0

                fold_results[method_name][clf_name]['recall'].append(recall)
                fold_results[method_name][clf_name]['f1'].append(f1)
                fold_results[method_name][clf_name]['gmean'].append(gmean)

        print(f"  Fold {fold_idx+1}/{N_FOLDS} complete")


    results = []
    stability = []
    for method_name in methods:
        for clf_name in CLASSIFIERS:
            r = fold_results[method_name][clf_name]
            
            # Save means for performance report
            results.append({
                'dataset': dataset_name,
                'method': method_name,
                'classifier': clf_name,
                'recall': np.mean(r['recall']),
                'f1_score': np.mean(r['f1']),
                'gmean': np.mean(r['gmean']),
            })
            
            # Save standard deviations for stability analysis
            stability.append({
                'dataset': dataset_name,
                'method': method_name,
                'classifier': clf_name,
                'recall_std': np.std(r['recall']),
                'f1_score_std': np.std(r['f1']),
                'gmean_std': np.std(r['gmean']),
            })

    return results, stability


def print_results_table(results_df, dataset_name):
    """Print a formatted results table matching the paper's layout."""
    df = results_df[results_df['dataset'] == dataset_name]
    if df.empty:
        return

    print(f"\n{'─'*90}")
    print(f"  Results: {dataset_name}")
    print(f"{'─'*90}")

    header = f"  {'Method':<16}"
    for clf in CLASSIFIERS:
        header += f"  │ {clf:^24}"
    print(header)

    subheader = f"  {'':16}"
    for _ in CLASSIFIERS:
        subheader += f"  │ {'Recall':>7} {'F1':>7} {'G-M':>7}"
    print(subheader)
    print(f"  {'─'*16}" + f"──┼{'─'*25}" * len(CLASSIFIERS))

    for method in df['method'].unique():
        row = f"  {method:<16}"
        for clf in CLASSIFIERS:
            sub = df[(df['method'] == method) & (df['classifier'] == clf)]
            if sub.empty:
                row += f"  │ {'N/A':>7} {'N/A':>7} {'N/A':>7}"
            else:
                s = sub.iloc[0]
                row += f"  │ {s['recall']:.3f}  {s['f1_score']:.3f}  {s['gmean']:.3f}"
        print(row)





def run_wilcoxon_tests(results_df, output_dir):
    """
    Run Wilcoxon Signed-Rank tests comparing KM-SMOTE+L1 and KM-SMOTE+L2
    against all other methods, per classifier and metric.

    The test uses 12 paired observations (one per dataset) for each
    (classifier, metric, reference_method vs comparison_method) combination.

    Results are saved to CSV files.
    """
    from scipy.stats import wilcoxon

    references = ["KM-SMOTE+L1", "KM-SMOTE+L2"]
    all_methods = results_df['method'].unique().tolist()
    datasets = results_df['dataset'].unique().tolist()

    for ref_method in references:
        print(f"\n{'='*60}")
        print(f"  Wilcoxon tests: {ref_method} as reference")
        print(f"{'='*60}")

        wilcoxon_results = []

        for clf_name in CLASSIFIERS:
            print(f"\n  Classifier: {clf_name}")
            for metric in ['recall', 'f1_score', 'gmean']:

                ref_scores = []
                for ds in datasets:
                    sub = results_df[
                        (results_df['dataset'] == ds) &
                        (results_df['method'] == ref_method) &
                        (results_df['classifier'] == clf_name)
                    ]
                    if not sub.empty:
                        ref_scores.append(sub.iloc[0][metric])

                if len(ref_scores) < 2:
                    continue

                for comp_method in all_methods:
                    if comp_method == ref_method:
                        continue

                    comp_scores = []
                    for ds in datasets:
                        sub = results_df[
                            (results_df['dataset'] == ds) &
                            (results_df['method'] == comp_method) &
                            (results_df['classifier'] == clf_name)
                        ]
                        if not sub.empty:
                            comp_scores.append(sub.iloc[0][metric])

                    if len(comp_scores) != len(ref_scores):
                        continue


                    try:
                        if ref_scores == comp_scores:
                            p_value = 1.0
                        else:
                            _, p_value = wilcoxon(ref_scores, comp_scores)
                    except ValueError:
                        p_value = 1.0

                    sig = '***' if p_value < 0.001 else                          '**'  if p_value < 0.01  else                          '*'   if p_value < 0.05  else ''

                    wilcoxon_results.append({
                        'reference': ref_method,
                        'classifier': clf_name,
                        'metric': metric,
                        'comparison': comp_method,
                        'p_value': p_value,
                        'significant': p_value < 0.05,
                    })

                    print(f"    {metric:>8} vs {comp_method:<16}: "
                          f"p={p_value:.4f} {sig}")


        wdf = pd.DataFrame(wilcoxon_results)
        ref_tag = ref_method.replace('+', '_').replace(' ', '_')
        out_path = os.path.join(output_dir, f"wilcoxon_{ref_tag}.csv")
        wdf.to_csv(out_path, index=False)
        print(f"\n  Saved: {out_path}")





def parse_args():
    parser = argparse.ArgumentParser(
        description="KM-SMOTE: Reproduce experiments from the paper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        '--dataset', type=str, default='all',
        help=f"Dataset name or 'all'. Options: {AVAILABLE_DATASETS}"
    )
    parser.add_argument(
        '--n_clusters', type=int, default=2,
        help="Number of KMedoids clusters (default: 2)"
    )
    parser.add_argument(
        '--k_neighbors', type=int, default=5,
        help="Number of SMOTE neighbors (default: 5)"
    )
    parser.add_argument(
        '--random_state', type=int, default=42,
        help="Random seed (default: 42)"
    )
    parser.add_argument(
        '--wilcoxon', action='store_true',
        help="Run Wilcoxon Signed-Rank statistical tests after experiments"
    )
    parser.add_argument(
        '--output_dir', type=str, default='results',
        help="Directory for output CSVs (default: results/)"
    )
    return parser.parse_args()


def main():
    args = parse_args()


    if args.dataset.lower() == 'all':
        datasets = AVAILABLE_DATASETS
    else:
        if args.dataset not in AVAILABLE_DATASETS:
            print(f"Error: Unknown dataset '{args.dataset}'")
            print(f"Available: {AVAILABLE_DATASETS}")
            sys.exit(1)
        datasets = [args.dataset]


    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    print("╔══════════════════════════════════════════════════════════╗")
    print("║          KM-SMOTE Experiment Pipeline                   ║")
    print("╠══════════════════════════════════════════════════════════╣")
    print(f"║  Datasets:     {len(datasets):>3} / {len(AVAILABLE_DATASETS)}                              ║")
    print(f"║  n_clusters:   {args.n_clusters:>3}                                    ║")
    print(f"║  k_neighbors:  {args.k_neighbors:>3}                                    ║")
    print(f"║  random_state:  {args.random_state:>3}                                    ║")
    print(f"║  CV folds:     {N_FOLDS:>3}                                    ║")
    print(f"║  Classifiers:  {', '.join(CLASSIFIERS.keys()):<36}  ║")
    print(f"║  Output:       {output_dir:<36}  ║")
    print("╚══════════════════════════════════════════════════════════╝")


    all_results = []
    all_stability = []
    total_start = time.time()

    for ds_name in datasets:
        try:
            results, stability = run_experiment(
                ds_name,
                n_clusters=args.n_clusters,
                k_neighbors=args.k_neighbors,
                random_state=args.random_state
            )
            all_results.extend(results)
            all_stability.extend(stability)

            results_df = pd.DataFrame(results)
            print_results_table(results_df, ds_name)

        except Exception as e:
            print(f"\n  [ERROR] Dataset '{ds_name}' failed: {e}")
            import traceback
            traceback.print_exc()
            continue

    total_time = time.time() - total_start

    if not all_results:
        print("\nNo results generated. Check dataset availability.")
        sys.exit(1)


    full_df = pd.DataFrame(all_results)
    results_path = os.path.join(output_dir, "experiment_results.csv")
    full_df.to_csv(results_path, index=False)

    stability_df = pd.DataFrame(all_stability)
    stability_path = os.path.join(output_dir, "experiment_metrics_stability.csv")
    stability_df.to_csv(stability_path, index=False)

    print(f"\n{'─'*60}")
    print(f"  Means saved to: {results_path}")
    print(f"  Stability metrics saved to: {stability_path}")
    print(f"  Total time: {total_time/60:.1f} minutes")
    print(f"{'─'*60}")


    if args.wilcoxon and len(datasets) >= 2:
        run_wilcoxon_tests(full_df, output_dir)
    elif args.wilcoxon and len(datasets) < 2:
        print("\n  [INFO] Wilcoxon tests require at least 2 datasets. Skipping.")


if __name__ == "__main__":
    main()

