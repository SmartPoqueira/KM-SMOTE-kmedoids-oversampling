#!/usr/bin/env python3
"""
Ablation Study: Geometric Analysis of Distance Metric Selection (L1 vs. L2)
==========================================================================

Empirical analysis and ablation study to characterize the structural 
properties of Manhattan (L1) vs. Euclidean (L2) distances within the 
KM-SMOTE framework.

Objectives:
  1. Evaluate medoid selection density across different norms.
  2. Analyze synthetic sample dispersion relative to the original manifold.
  3. Quantify extrapolation and interpolation behavior for L1 and L2.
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

from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from sklearn_extra.cluster import KMedoids
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datasets.loader import load_dataset
from km_smote import KMSMOTE

warnings.filterwarnings('ignore')

DATASET = 'smart_poqueira'
RANDOM_STATE = 42
N_CLUSTERS = 2
K_NEIGHBORS = 5
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
os.makedirs(OUTPUT_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi': 150,
})

def get_medoids_and_density(X_minority, metric):
    """
    Finds the medoids using KMedoids with the given metric and computes 
    their local density (mean distance to nearest k=5 neighbors using the same metric).
    """
    km = KMedoids(n_clusters=N_CLUSTERS, metric=metric, random_state=RANDOM_STATE)
    km.fit(X_minority)
    
    medoids = km.cluster_centers_
    
    nn = NearestNeighbors(n_neighbors=min(5, len(X_minority)), metric=metric)
    nn.fit(X_minority)
    distances, _ = nn.kneighbors(medoids)
    
    avg_density = np.mean(distances[:, 1:]) 
    return medoids, avg_density

def analyze_synthetic_dispersion(synthetic_points, X_minority, metric):
    """
    Calculates how far the synthetic points land from the real minority points.
    Higher values imply samples are generated in sparser regions (extrapolation).
    """
    nn = NearestNeighbors(n_neighbors=1, metric=metric)
    nn.fit(X_minority)
    distances, _ = nn.kneighbors(synthetic_points)
    
    mean_dist_to_real = np.mean(distances)
    std_dist_to_real = np.std(distances)
    
    centroid = np.mean(synthetic_points, axis=0)
    
    if metric == 'manhattan':
        dispersion = np.mean(np.sum(np.abs(synthetic_points - centroid), axis=1))
    else:
        dispersion = np.mean(np.linalg.norm(synthetic_points - centroid, axis=1))
        
    return mean_dist_to_real, std_dist_to_real, dispersion

def plot_projections(X_org_min, medoids_l1, syn_l1, medoids_l2, syn_l2, class_label):
    """
    Generates t-SNE side-by-side plots for L1 and L2 methods comparing 
    original points, medoids, and generated synthetic samples.
    """
    print(f"  Generating t-SNE projections for Class {class_label}...")
    
    all_points = np.vstack((X_org_min, medoids_l1, medoids_l2, syn_l1, syn_l2))
    
    tsne = TSNE(n_components=2, random_state=RANDOM_STATE, perplexity=30)
    all_tsne = tsne.fit_transform(all_points)
    
    def extract_offsets(proj_data):
        offset = 0
        p_org = proj_data[offset:offset+len(X_org_min)]; offset += len(X_org_min)
        p_m1  = proj_data[offset:offset+len(medoids_l1)]; offset += len(medoids_l1)
        p_m2  = proj_data[offset:offset+len(medoids_l2)]; offset += len(medoids_l2)
        p_s1  = proj_data[offset:offset+len(syn_l1)]; offset += len(syn_l1)
        p_s2  = proj_data[offset:offset+len(syn_l2)]
        return p_org, p_m1, p_m2, p_s1, p_s2

    tsne_org, tsne_m1, tsne_m2, tsne_s1, tsne_s2 = extract_offsets(all_tsne)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f"t-SNE Projection (Class {class_label})", fontsize=16, fontweight='bold')
    
    org_s = 80
    syn_s = 150
    med_s = 700
    
    color_org = 'k'      
    color_l1  = 'g'      
    color_l2  = 'purple' 
    
    axes[0].scatter(tsne_org[:, 0], tsne_org[:, 1], c=color_org, alpha=0.3, label='Original Minority', s=org_s, edgecolors='none')
    axes[0].scatter(tsne_s1[:, 0], tsne_s1[:, 1], c=color_l1, alpha=0.8, label='KM-SMOTE L1 (Synthetic)', marker='X', s=syn_s, edgecolors='white', linewidths=0.5)
    axes[0].scatter(tsne_m1[:, 0], tsne_m1[:, 1], c=color_l1, marker='*', s=med_s, edgecolors='black', linewidths=1.5, label='L1 Medoids')
    axes[0].set_title("KM-SMOTE + Manhattan (L1)", fontsize=14)
    leg0 = axes[0].legend(fontsize=11)
    for handle in leg0.legend_handles:
        if 'Medoids' in handle.get_label():
            handle.set_sizes([300])
    axes[0].grid(alpha=0.3, linestyle='--')
    
    axes[1].scatter(tsne_org[:, 0], tsne_org[:, 1], c=color_org, alpha=0.3, label='Original Minority', s=org_s, edgecolors='none')
    axes[1].scatter(tsne_s2[:, 0], tsne_s2[:, 1], c=color_l2, alpha=0.8, label='KM-SMOTE L2 (Synthetic)', marker='X', s=syn_s, edgecolors='white', linewidths=0.5)
    axes[1].scatter(tsne_m2[:, 0], tsne_m2[:, 1], c=color_l2, marker='*', s=med_s, edgecolors='black', linewidths=1.5, label='L2 Medoids')
    axes[1].set_title("KM-SMOTE + Euclidean (L2)", fontsize=14)
    leg1 = axes[1].legend(fontsize=11)
    for handle in leg1.legend_handles:
        if 'Medoids' in handle.get_label():
            handle.set_sizes([300])
    axes[1].grid(alpha=0.3, linestyle='--')
    
    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.90)
    plt.savefig(os.path.join(OUTPUT_DIR, f'tsne_ablation_class_{class_label}.png'), dpi=600)
    plt.close()

def main():
    print(f"\nLoading dataset: {DATASET}")
    
    X, y = load_dataset(DATASET)
    print(f"  Overall shape: {X.shape}, Classes distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

    counter = Counter(y)
    majority_class = max(counter, key=counter.get)
    minority_classes = [c for c in counter if c != majority_class]
    
    results = []

    for cls in minority_classes:
        print(f"\n{'─'*60}")
        print(f"  Analyzing Minority Class: {cls}")
        print(f"{'─'*60}")
        
        org_mask = y == cls
        X_minority = X[org_mask]
        
        medoids_l1, density_l1 = get_medoids_and_density(X_minority, 'manhattan')
        medoids_l2, density_l2 = get_medoids_and_density(X_minority, 'euclidean')
        
        mean_pairwise_l1 = np.mean(NearestNeighbors(n_neighbors=len(X_minority), metric='manhattan').fit(X_minority).kneighbors(X_minority)[0])
        mean_pairwise_l2 = np.mean(NearestNeighbors(n_neighbors=len(X_minority), metric='euclidean').fit(X_minority).kneighbors(X_minority)[0])
        
        rel_density_l1 = density_l1 / mean_pairwise_l1
        rel_density_l2 = density_l2 / mean_pairwise_l2
        
        print(f"  [Medoids] L1 Medoid Relative Sparsity (MRS): {rel_density_l1:.4f}")
        print(f"  [Medoids] L2 Medoid Relative Sparsity (MRS): {rel_density_l2:.4f}")
        
        km_l1 = KMSMOTE(distance='manhattan', n_clusters=N_CLUSTERS, k_neighbors=K_NEIGHBORS, random_state=RANDOM_STATE)
        X_res_l1, y_res_l1 = km_l1.fit_resample(X, y)
        syn_l1 = X_res_l1[len(X):][y_res_l1[len(y):] == cls]
        
        km_l2 = KMSMOTE(distance='euclidean', n_clusters=N_CLUSTERS, k_neighbors=K_NEIGHBORS, random_state=RANDOM_STATE)
        X_res_l2, y_res_l2 = km_l2.fit_resample(X, y)
        syn_l2 = X_res_l2[len(X):][y_res_l2[len(y):] == cls]
        
        mean_syn_l1, std_syn_l1, disp_l1 = analyze_synthetic_dispersion(syn_l1, X_minority, 'manhattan')
        mean_syn_l2, std_syn_l2, disp_l2 = analyze_synthetic_dispersion(syn_l2, X_minority, 'euclidean')
        
        rel_syn_l1 = mean_syn_l1 / mean_pairwise_l1
        rel_syn_l2 = mean_syn_l2 / mean_pairwise_l2
        
        print(f"  [Synthetic] L1 Synthetic Distance to Real (SDR): {rel_syn_l1:.4f} ± {std_syn_l1/mean_pairwise_l1:.4f}")
        print(f"  [Synthetic] L2 Synthetic Distance to Real (SDR): {rel_syn_l2:.4f} ± {std_syn_l2/mean_pairwise_l2:.4f}")
        
        results.append({
            'class': cls,
            'metric': 'manhattan',
            'MRS': rel_density_l1,
            'SDR': rel_syn_l1,
            'synthetic_dispersion': disp_l1 / mean_pairwise_l1
        })
        results.append({
            'class': cls,
            'metric': 'euclidean',
            'MRS': rel_density_l2,
            'SDR': rel_syn_l2,
            'synthetic_dispersion': disp_l2 / mean_pairwise_l2
        })
        
        plot_projections(X_minority, medoids_l1, syn_l1, medoids_l2, syn_l2, cls)

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUTPUT_DIR, 'distance_ablation_metrics.csv'), index=False)
    
    print("\n  Comparing metrics (averaged across minority classes):")
    avg = df.groupby('metric').mean().round(4)
    print(avg[['MRS', 'SDR', 'synthetic_dispersion']].to_string())
    
if __name__ == '__main__':
    main()
