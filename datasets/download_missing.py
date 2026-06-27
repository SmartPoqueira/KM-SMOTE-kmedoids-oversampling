import os
import zipfile
import tarfile
import requests
from tqdm import tqdm

DATA_DIR = os.path.join(os.path.dirname(__file__))

DOWNLOAD_URLS = {
    'arrhythmia':      'https://archive.ics.uci.edu/ml/machine-learning-databases/arrhythmia/arrhythmia.data',
    'arcene':          'https://archive.ics.uci.edu/static/public/167/arcene.zip',
    'leukemia':        'https://hastie.su.domains/DATA/leukemia_big.csv',
    'human_activity':  'https://archive.ics.uci.edu/ml/machine-learning-databases/00240/UCI%20HAR%20Dataset.zip',
}

def download_file(url, dest_path):
    print(f"Downloading {url}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024
    t = tqdm(total=total_size, unit='iB', unit_scale=True)
    with open(dest_path, 'wb') as f:
        for data in response.iter_content(block_size):
            t.update(len(data))
            f.write(data)
    t.close()

def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # 1. Arrhythmia
    arr_dir = os.path.join(DATA_DIR, 'arrhythmia')
    os.makedirs(arr_dir, exist_ok=True)
    arr_file = os.path.join(arr_dir, 'arrhythmia.data')
    if not os.path.exists(arr_file):
        download_file(DOWNLOAD_URLS['arrhythmia'], arr_file)

    # 2. Leukemia
    leuk_file = os.path.join(DATA_DIR, 'leukemia_big.csv')
    if not os.path.exists(leuk_file):
        download_file(DOWNLOAD_URLS['leukemia'], leuk_file)

    # 3. Human Activity Recognition
    har_zip = os.path.join(DATA_DIR, 'har.zip')
    if not os.path.exists(os.path.join(DATA_DIR, 'UCI HAR Dataset')):
        download_file(DOWNLOAD_URLS['human_activity'], har_zip)
        print("Extracting HAR dataset...")
        with zipfile.ZipFile(har_zip, 'r') as zip_ref:
            zip_ref.extractall(DATA_DIR)
        os.remove(har_zip)

    # 4. Arcene
    arc_zip = os.path.join(DATA_DIR, 'arcene.zip')
    arc_final_dir = os.path.join(DATA_DIR, 'arcene', 'ARCENE')
    if not os.path.exists(arc_final_dir):
        download_file(DOWNLOAD_URLS['arcene'], arc_zip)
        print("Extracting Arcene dataset...")
        os.makedirs(os.path.join(DATA_DIR, 'arcene'), exist_ok=True)
        with zipfile.ZipFile(arc_zip, 'r') as zip_ref:
            zip_ref.extractall(os.path.join(DATA_DIR, 'arcene'))
        os.remove(arc_zip)

    print("\n✅ All missing datasets downloaded and extracted successfully!")

if __name__ == "__main__":
    main()
