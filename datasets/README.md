# Dataset Acquisition Manual

This directory serves as the unified storage for all benchmark datasets evaluated in the KM-SMOTE project. To comply with licensing and copyright restrictions, raw data files are not included in the repository.

## Automated Datasets
The following datasets are automatically fetched from the UCI Machine Learning Repository via the `ucimlrepo` library during the first execution of `main_experiments.py`:
- NHANES
- Room Occupancy
- Statlog Satellite
- Gas Sensor Array Drift
- Students' Performance
- Ionosphere
- Toxicity

## Manual Datasets
The following datasets require manual download due to specific host-provider terms. Please download them and place the resulting files in this `datasets/` directory:

| Dataset | Source URL | Expected Filename(s) |
| :--- | :--- | :--- |
| **Smart Poqueira** | [Zenodo (10.5281/zenodo.10828523)](https://doi.org/10.5281/zenodo.10828523) | `smart_poqueira.csv` |
| **Leukemia** | [Stanford (Hastie et al.)](https://hastie.su.domains/CASI_files/DATA/leukemia.html) | `leukemia_big.csv` |
| **Arrhythmia** | [UCI Repository (Dataset ID: 5)](https://archive.ics.uci.edu/dataset/5/arrhythmia) | `arrhythmia/` folder |
| **Arcene** | [UCI Repository (Dataset ID: 167)](https://archive.ics.uci.edu/dataset/167/arcene) | `arcene/` folder |
| **Human Activity** | [UCI Repository (Dataset ID: 240)](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) | `UCI HAR Dataset/` folder |

## Preprocessing Note
The `datasets/loader.py` script handles all data loading, imputation, and feature scaling (`StandardScaler`). Ensure the directory structure matches the table above for successful loading.
