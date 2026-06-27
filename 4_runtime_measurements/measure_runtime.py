import os
import sys
import time
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.loader import load_dataset
from main_experiments import build_oversampling_methods

def main():
    datasets_to_test = [
        "nhanes", "room_occupancy", "statlog_satellite", "gas_sensor", 
        "students_performance", "smart_poqueira", "human_activity", 
        "ionosphere", "arrhythmia", "toxicity", "arcene", "leukemia"
    ]

    results = []
    
    n_clusters = 2
    k_neighbors = 5
    random_state = 42

    output_dir = os.path.dirname(os.path.abspath(__file__))

    print(" EMPIRICAL RUNTIME MEASUREMENTS (OVERSAMPLING ONLY)")

    for dataset_name in datasets_to_test:
        print(f"\n▶ Dataset: {dataset_name}")
        try:
            X, y = load_dataset(dataset_name)
        except Exception as e:
            print(f"  [!] Failed to load {dataset_name}: {e}")
            continue
            
        methods = build_oversampling_methods(n_clusters, k_neighbors, random_state)
        
        dataset_times = {'Dataset': dataset_name}
        
        for method_name, oversampler in methods.items():
            if method_name == 'None' or oversampler is None:
                continue
                
            print(f"   ├─ Running {method_name:<15} ... ", end="", flush=True)
            try:
                start_time = time.time()
                oversampler.fit_resample(X, y)
                end_time = time.time()
                
                elapsed = end_time - start_time
                print(f"{elapsed:.4f}s")
            except Exception as e:
                print(f"FAILED ({e})")
                elapsed = float('nan')
                
            dataset_times[method_name] = round(elapsed, 4)
            
        results.append(dataset_times)

    df = pd.DataFrame(results)
    
    cols = ['Dataset', 'SMOTE', 'SMOTE-ENN', 'KMeans-SMOTE', 'CURE-SMOTE', 'KM-SMOTE+L1', 'KM-SMOTE+L2']
    cols = [c for c in cols if c in df.columns]
    df = df[cols]
    
    csv_path = os.path.join(output_dir, "runtime_measurements.csv")
    df.to_csv(csv_path, index=False)

    print(df.to_string(index=False))
    print(f"\n Results saved to: {csv_path}")

if __name__ == "__main__":
    main()
