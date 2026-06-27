import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 14,
    'axes.labelsize': 14,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'legend.fontsize': 16,
    'axes.titlepad': 15
})

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(base_dir, '..', 'results', 'experiment_results.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} no encontrado.")
        return

    df = pd.read_csv(csv_path)

    datasets_map = [
        "nhanes", "room_occupancy", "statlog_satellite", "gas_sensor",
        "students_performance", "smart_poqueira", "human_activity",
        "ionosphere", "arrhythmia", "toxicity", "arcene", "leukemia"
    ]
    methods = ['None', 'SMOTE', 'SMOTE-ENN', 'KMeans-SMOTE', 'CURE-SMOTE', 'KM-SMOTE+L1', 'KM-SMOTE+L2']
    classifiers = ["KNN", "MLP", "LR", "SVM"]
    
    metrics = [
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("gmean", "G-Mean")
    ]
    
    refs = {'L1': 'KM-SMOTE+L1', 'L2': 'KM-SMOTE+L2'}
    alpha = 0.05
    epsilon = 0.005

    for metric_col, human_label in metrics:
        # Pre-extract target arrays shape (4 classifiers, 12 datasets, 7 methods)
        all_scores = {clf: [] for clf in classifiers}
        for clf in classifiers:
            clf_scores = []
            for dt in datasets_map:
                dt_scores = []
                for meth in methods:
                    # Exact string matching 
                    meth_csv = "KM-SMOTE+L1" if meth == "KM-SMOTE+$L_1$" else meth
                    meth_csv = "KM-SMOTE+L2" if meth_csv == "KM-SMOTE+$L_2$" else meth_csv
                    
                    val_series = df[(df['dataset'] == dt) & (df['method'] == meth_csv) & (df['classifier'] == clf)][metric_col]
                    val = val_series.values[0] if len(val_series) > 0 else 0.0
                    dt_scores.append(val)
                clf_scores.append(dt_scores)
            all_scores[clf] = np.array(clf_scores)

        # Ahora computamos L1 y L2 para esta métrica
        for ref_key, ref_method in refs.items():
            reduced_methods = [m for m in methods if m != ref_method]
            target_method_index = methods.index(ref_method)

            # Para matriz pivotada: Filas=Classifiers, Columnas=Methods
            df_metric = pd.DataFrame(index=classifiers, columns=reduced_methods, dtype=float)

            for clf in classifiers:
                target_scores = all_scores[clf][:, target_method_index]
                for method in reduced_methods:
                    comp_index = methods.index(method)
                    compared_scores = all_scores[clf][:, comp_index]
                    
                    if np.all(target_scores == compared_scores):
                        p_value = 1.0
                    else:
                        try:
                            _, p_value = wilcoxon(target_scores, compared_scores, alternative='greater', zero_method='zsplit')
                        except ValueError:
                            p_value = 1.0
                    
                    df_metric.loc[clf, method] = float(round(p_value, 4))
            
            # Guardamos el CSV final para esta métrica
            csv_out = os.path.join(results_dir, f"wilcoxon_{ref_key}_{metric_col}.csv")
            df_metric.to_csv(csv_out)
            
            # Guardamos el heatmap de colores
            mat = df_metric.values
            norm = TwoSlopeNorm(vmin=0, vcenter=alpha + epsilon, vmax=mat.max() if mat.max() > (alpha+epsilon) else 1.0)
            
            plt.figure(figsize=(8, 5))
            sns.heatmap(
                mat,
                cmap="coolwarm",
                norm=norm,
                annot=True,
                fmt=".4f",
                xticklabels=reduced_methods,
                yticklabels=classifiers,
                cbar_kws={"label": "p-value"}
            )
            # Decoramos para presentación
            display_ref = "KM-SMOTE+$L_1$" if ref_key == 'L1' else "KM-SMOTE+$L_2$"
            display_methods = ["KM-SMOTE+$L_1$" if m=="KM-SMOTE+L1" else m for m in reduced_methods]
            display_methods = ["KM-SMOTE+$L_2$" if m=="KM-SMOTE+L2" else m for m in display_methods]
            plt.gca().set_xticklabels(display_methods)
            
            plt.title(f"p-values {human_label} ({display_ref} vs others)", pad=10)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            png_path = os.path.join(results_dir, f"wilcoxon_heatmap_{ref_key}_{metric_col}.png")
            plt.savefig(png_path, dpi=300)
            plt.close()

    print("✅ Todo consolidado con éxito: Matrices de p-values en .csv y Heatmaps visuales.")
    print("✅ Guardado en 'results/'")

if __name__ == "__main__":
    main()
