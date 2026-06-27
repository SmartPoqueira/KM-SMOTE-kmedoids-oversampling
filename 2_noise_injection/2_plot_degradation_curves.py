#!/usr/bin/env python3
"""
Noise Robustness Average Curves Generator
=========================================

Reads the generated CSV results and outputs the average degradation curves
for Recall, F1-Score, and G-Mean metrics across varying noise levels.

Usage:
    python 2_noise_injection/2_plot_degradation_curves.py
"""

import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

NOISE_LEVELS = [0.0, 0.05, 0.10, 0.20]

METHOD_COLORS = {
    'None':          'k',
    'SMOTE':         'b',
    'SMOTE-ENN':     'r',
    'KMeans-SMOTE':  'brown',
    'CURE-SMOTE':    'orange',
    'KM-SMOTE+L1':   'g',
    'KM-SMOTE+L2':   'purple',
}

METHOD_MARKERS = {
    'None':          'o',
    'SMOTE':         's',
    'SMOTE-ENN':     '^',
    'KMeans-SMOTE':  'D',
    'CURE-SMOTE':    'v',
    'KM-SMOTE+L1':   'P',
    'KM-SMOTE+L2':   'X',
}

plt.rcParams.update({
    'font.family':    'DejaVu Sans',
    'font.size':      11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi':     150,
    'axes.spines.top':   False,
    'axes.spines.right': False,
})

def plot_degradation_avg(df, output_dir):
    """
    Averaged across all classifiers - cleaner view for benchmarking analysis.
    One subplot per metric.
    """
    metrics = ['recall', 'f1_score', 'gmean']
    metric_labels = {'recall': 'Recall', 'f1_score': 'F1-Score', 'gmean': 'G-Mean'}
    methods = [m for m in METHOD_COLORS if m in df['method'].unique() and m != 'None']

    avg = df.groupby(['method', 'noise_level'])[metrics].mean().reset_index()

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, metric in zip(axes, metrics):
        for method in methods:
            m_data = avg[avg['method'] == method].sort_values('noise_level')
            color  = METHOD_COLORS.get(method, '#333')
            marker = METHOD_MARKERS.get(method, 'o')

            ax.plot(
                m_data['noise_level'] * 100,
                m_data[metric],
                marker=marker, color=color, linewidth=2.2, markersize=6,
                label=method
            )

        ax.set_xlabel('Label Noise Level (%)')
        ax.set_ylabel(metric_labels[metric])
        ax.set_title(metric_labels[metric])
        ax.set_xticks([lvl * 100 for lvl in NOISE_LEVELS])
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.grid(True, alpha=0.3, linestyle='--')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc='lower center', ncol=3, frameon=False,
        fontsize=11, bbox_to_anchor=(0.5, -0.15)
    )
    plt.subplots_adjust(bottom=0.25)

    fig.suptitle(
        'Metrics degradation under artificial label noise (5-fold CV).',
        fontsize=15, y=1.02
    )

    plt.tight_layout()
    fname = os.path.join(output_dir, 'degradation_curves_avg2.png')
    plt.savefig(fname, bbox_inches='tight', dpi=600)
    plt.close()
    print(f"Saved: {fname}")

def main():
    """
    Main execution block to load data and plot results.
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(current_dir, 'results')
    csv_path = os.path.join(results_dir, 'noise_robustness_results.csv')
    
    if not os.path.exists(csv_path):
        print(f"Results CSV not found at: {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    df['method'] = df['method'].fillna('None')
    
    plot_degradation_avg(df, results_dir)

if __name__ == '__main__':
    main()
