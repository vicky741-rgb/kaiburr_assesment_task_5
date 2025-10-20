import requests
import zipfile
import io
import pandas as pd
from pathlib import Path
import sys


DOWNLOAD_URLS = [
    # Common CFPB file location
    'https://files.consumerfinance.gov/ccdb/complaints.csv.zip',
    'https://files.consumerfinance.gov/ccdb/complaints.csv',
    # Fallback mirror (may not exist)
    'https://www.consumerfinance.gov/data-research/consumer-complaints/search/api/v1/complaints.csv'
]


def download_file(url, dest_path):
    """Stream-download a file from url to dest_path with basic progress feedback."""
    print(f"Attempting download from: {url}")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = r.headers.get('content-length')
        if total is not None:
            total = int(total)
            print(f"Remote file size: {total / (1024*1024):.2f} MB")
        chunk_size = 1024 * 1024
        downloaded = 0
        with open(dest_path, 'wb') as f:
            for chunk in r.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total:
                        pct = downloaded / total * 100
                        print(f"Downloaded {downloaded / (1024*1024):.2f} MB ({pct:.1f}%)", end='\r')
    print('\nDownload completed.')


def try_download_dataset(data_dir='data'):
    Path(data_dir).mkdir(exist_ok=True)
    csv_path = Path(data_dir) / 'consumer_complaints.csv'
    zip_path = Path(data_dir) / 'consumer_complaints.csv.zip'

    if csv_path.exists():
        # Quick sanity check: ensure file isn't an HTML page saved as .csv
        try:
            with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
                start = f.read(1024).lower()
                if '<!doctype' in start or '<html' in start:
                    print(f"Found existing file at {csv_path} but it looks like HTML (probably a bad download). Will attempt to extract from ZIP or re-download.")
                else:
                    print(f"Dataset already present at {csv_path}")
                    return csv_path
        except Exception:
            # If we cannot read it, attempt to re-download
            print(f"Unable to validate existing file at {csv_path}; will attempt to repair or re-download.")

    for url in DOWNLOAD_URLS:
        try:
            # If url looks like a zip file, download to zip_path
            if url.endswith('.zip'):
                download_file(url, zip_path)
                # Try to extract complaints.csv from the zip
                try:
                    with zipfile.ZipFile(zip_path, 'r') as z:
                        # Find candidate CSV names
                        candidates = [n for n in z.namelist() if n.lower().endswith('.csv')]
                        if not candidates:
                            print('No CSV found inside the ZIP archive.')
                            continue
                        # Prefer complaints.csv-like name
                        member = None
                        for c in candidates:
                            if 'complaint' in c.lower() or 'complaints' in c.lower():
                                member = c
                                break
                        if member is None:
                            member = candidates[0]
                        print(f"Extracting {member} to {csv_path}")
                        with z.open(member) as src, open(csv_path, 'wb') as dst:
                            dst.write(src.read())
                    # Remove zip
                    try:
                        zip_path.unlink()
                    except Exception:
                        pass
                    return csv_path
                except zipfile.BadZipFile:
                    print('Downloaded file is not a valid ZIP archive.')
                    continue
            else:
                # Non-zip URL — download directly to csv_path
                download_file(url, csv_path)
                return csv_path
        except Exception as e:
            print(f"Failed to download from {url}: {e}")
            continue

    raise RuntimeError('Failed to download dataset from known sources. Please download manually and place in data/consumer_complaints.csv')


def prepare_dataset(csv_path):
    """Load CSV, filter to target categories, and save processed_data.csv"""
    print('Loading dataset...')
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Original dataset size: {len(df)} rows")

    target_products = [
        'Credit reporting, credit repair services, or other personal consumer reports',
        'Debt collection',
        'Consumer Loan',
        'Mortgage'
    ]

    df_filtered = df[df['Product'].isin(target_products)].copy()
    df_filtered = df_filtered.dropna(subset=['Consumer complaint narrative'])

    category_mapping = {
        target_products[0]: 0,
        target_products[1]: 1,
        target_products[2]: 2,
        target_products[3]: 3
    }
    df_filtered['label'] = df_filtered['Product'].map(category_mapping)

    out_path = Path('data') / 'processed_data.csv'
    df_filtered[['Consumer complaint narrative', 'label']].to_csv(out_path, index=False)
    print(f"\nFiltered dataset size: {len(df_filtered)} rows")
    print(f"Processed data saved to {out_path}")


def download_and_prepare():
    csv_path = try_download_dataset('data')
    prepare_dataset(csv_path)


if __name__ == '__main__':
    try:
        download_and_prepare()
    except Exception as e:
        print('Error during download/prepare:', e)
        sys.exit(1)