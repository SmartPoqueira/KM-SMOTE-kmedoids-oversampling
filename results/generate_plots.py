"""
KM-SMOTE: Performance Visualization Script
==========================================
Generates high-resolution faceted bar plots for benchmark results, 
including standard deviation error bars.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Plotting configuration for high-quality publication figures
plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 22,
    'axes.labelsize': 18,
    'xtick.labelsize': 16,
    'ytick.labelsize': 16,
    'legend.fontsize': 20,
    'figure.dpi': 300
})

# File paths (local to the results/ directory)
MEANS_FILE = os.path.join(os.path.dirname(__file__), "experiment_results.csv")
STDS_FILE  = os.path.join(os.path.dirname(__file__), "experiment_metrics_stability.csv")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "plots")

os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_benchmark_grid(df, metric, output_filename):
    """Generates a 3x4 grid of bar plots for the 12 benchmark datasets."""
    classifiers = ['KNN', 'MLP', 'LR', 'SVM']
    methods_csv = ['None', 'SMOTE', 'SMOTE-ENN', 'KMeans-SMOTE', 'CURE-SMOTE', 'KM-SMOTE+L1', 'KM-SMOTE+L2']
    methods_label = ['None', 'SMOTE', 'SMOTE-ENN', 'KMeans-SMOTE', 'CURE-SMOTE', 'KM-SMOTE+$L_1$', 'KM-SMOTE+$L_2$']
    colors = ['k', 'b', 'r', 'brown', 'orange', 'g', 'purple']
    
    datasets = [
        "nhanes", "room_occupancy", "statlog_satellite", "gas_sensor",
        "students_performance", "smart_poqueira", "human_activity",
        "ionosphere", "arrhythmia", "toxicity", "arcene", "leukemia"
    ]
    titles = [
        "NHANES", "Room Occupancy", "Statlog Satellite", "Gas Sensor Array Drift",
        "Students' Performance", "Smart Poqueira", "Human Activity Recognition",
        "Ionosphere", "Arrhythmia", "Toxicity", "Arcene", "Leukemia"
    ]

    metric_map = {'f1_score': 'F1-Score', 'gmean': 'G-Mean', 'recall': 'Recall'}

    x = np.arange(len(classifiers))
    bar_width = 0.1
    eps = 0.005

    fig, axs = plt.subplots(3, 4, figsize=(28, 18))
    
    for i, ax in enumerate(axs.flat):
        ds_name = datasets[i]
        
        scores, err_low, err_high = [], [], []
        
        for clf in classifiers:
            clf_scores, clf_low, clf_high = [], [], []
            for m_csv in methods_csv:
                row = df[(df['dataset'] == ds_name) & (df['method'] == m_csv) & (df['classifier'] == clf)]
                if not row.empty:
                    val = row[metric].values[0]
                    std = row[f"{metric}_std"].values[0]
                    # Boundary-aware error bars
                    clf_scores.append(val)
                    clf_low.append(min(std, val))
                    clf_high.append(min(std, 1.0 - val))
                else:
                    clf_scores.append(0.0); clf_low.append(0.0); clf_high.append(0.0)
            
            scores.append(clf_scores)
            err_low.append(clf_low)
            err_high.append(clf_high)
        
        # Plotting methods
        for j in range(len(methods_csv)):
            vals = [s[j] for s in scores]
            y_err = [[l[j] for l in err_low], [h[j] for h in err_high]]
            ax.bar(x + j * bar_width, vals, yerr=y_err, width=bar_width,
                   alpha=0.7, color=colors[j], label=methods_label[j], capsize=3)
            
        # Adaptive y-axis scaling
        all_points = [v - l for s, l in zip(scores, err_low) for v, l in zip(s, l)] + \
                     [v + h for s, h in zip(scores, err_high) for v, h in zip(s, h)]
        y_min, y_max = min(all_points) - eps, max(all_points) + eps
        ax.set_ylim(max(0, y_min), min(1.05, y_max))
        
        ax.set_title(titles[i])
        ax.set_xticks(x + bar_width * (len(methods_label) - 1) / 2)
        ax.set_xticklabels(classifiers)
        ax.set_ylabel(metric_map[metric])
        ax.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.2f'))
        ax.grid(True, axis='y', linestyle='--', alpha=0.5)

    fig.legend(methods_label, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.05))
    plt.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.05, hspace=0.3, wspace=0.3)
    
    plt.savefig(os.path.join(OUTPUT_DIR, output_filename), bbox_inches='tight')
    plt.close()

if __name__ == "__main__":
    if os.path.exists(MEANS_FILE) and os.path.exists(STDS_FILE):
        df_m = pd.read_csv(MEANS_FILE)
        df_s = pd.read_csv(STDS_FILE)
        merged_df = pd.merge(df_m, df_s, on=['dataset', 'method', 'classifier'])
        
        print("Generating professional grid plots...")
        for m_name in ['f1_score', 'gmean', 'recall']:
            plot_benchmark_grid(merged_df, m_name, f"grid_{m_name}_results.png")
        print("Done. Figures saved in 'plots/' directory.")
