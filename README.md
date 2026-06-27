# KM-SMOTE: K-Medoids based Oversampling for High-Dimensional and Noisy Data

KM-SMOTE is a robust oversampling algorithm designed to handle class imbalance in complex datasets characterized by noise and high dimensionality. Unlike traditional centroid-based approaches, KM-SMOTE utilizes **K-Medoids** to anchor synthetic data generation around actual, robust data points (medoids), minimizing the influence of outliers.

## Key Features
- **Medoid-Anchored Generation**: Uses actual data points as cluster centers to resist label noise.
- **Manhattan (L₁) vs. Euclidean (L₂) Support**: Optimized for high-dimensional spaces where traditional distance metrics lose discriminative power.
- **Localized Interpolation**: Restricts synthetic sample generation to intra-cluster regions to prevent manifold overlapping.

## Data Availability
To comply with licensing and copyright restrictions, raw datasets are not bundled with this repository. 
- **Automated Download**: The `datasets/loader.py` script automatically fetches standard benchmarks (e.g., UCI Repository) using the `ucimlrepo` library during the first execution.
- **Manual Datasets**: For specific or private datasets (e.g., Smart Poqueira, Leukemia), please download them from the links provided in `datasets/README.md` and place them inside the `datasets/` directory.

## Repository Structure

```text
.
├── km_smote.py                # Core implementation of the KMSMOTE algorithm
├── main_experiments.py        # Main benchmarking pipeline
├── datasets/                  # Unified data module (logic + manual files)
│   ├── loader.py              # Preprocessing and loading logic
│   └── README.md              # Detailed download instructions for reviewers
├── 1_sensitivity_analysis/    # Hyperparameter stability analysis
├── 2_noise_injection/         # Robustness study
├── 3_ablation_study/          # Geometric analysis
├── 4_runtime_measurements/    # Efficiency benchmarks
├── results/                   # UNIFIED: Output CSVs, PNGs, and plotting script
│   ├── experiment_results.csv
│   └── generate_plots.py      # Main visualization script
└── statistical_test/          # Wilcoxon signed-rank analysis
```

1. Clone the repository:
   ```bash
   git clone https://github.com/SmartPoqueira/KM-SMOTE-kmedoids-oversampling.git
   cd KM-SMOTE-kmedoids-oversampling
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage Manual

### 1. Running the Main Benchmark
To execute the full experimental pipeline across the 12 benchmark datasets:
```bash
python3 main_experiments.py
```
Results will be saved in `results/experiment_results.csv`.

### 2. Sensitivity Analysis
To analyze how the number of clusters ($K$) and neighbors ($k_s$) affect performance:
```bash
python3 1_sensitivity_analysis/sensitivity_analysis.py
```

### 3. Noise Robustness Study
To evaluate algorithm stability under artificial label noise (5%, 10%, 20%):
```bash
python3 2_noise_injection/1_run_noise_robustness_study.py
```

### 4. Geometric Ablation
To generate t-SNE projections and verify Medoid Relative Sparsity (MRS) and Synthetic Distance to Real (SDR) metrics:
```bash
python3 3_ablation_study/distance_metric_analysis.py
```

### 5. Runtime Benchmarking
To measure empirical execution times for all oversampling methods:
```bash
python3 4_runtime_measurements/measure_runtime.py
```

## Experimental Reproducibility
All experiments are conducted using:
- **Seed**: `42` (Fixed for all stochastic processes including clustering initialization, oversampling generation, cross-validation folds, and classifier training).
- **Preprocessing**: 
  - Missing values imputed using the median (numeric) and mode (categorical).
  - Categorical features encoded via `OrdinalEncoder`.
  - Numerical features scaled to zero mean and unit variance using `StandardScaler`.
  - Completely null columns removed.
- **Evaluation**: 5-fold Stratified Cross-Validation.
- **Metrics**: G-Mean, F1-Score, and Recall.
