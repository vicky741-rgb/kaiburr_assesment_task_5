import argparse
import os
import sys
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description='Prepare and label consumer complaints CSV')
    parser.add_argument('--csv', '-c', default='data/consumer_complaints.csv',
                        help='Path to the consumer_complaints.csv file')
    parser.add_argument('--out', '-o', default='data/processed_data.csv',
                        help='Path to write processed output CSV')
    args = parser.parse_args()

    csv_path = args.csv
    out_path = args.out

    # Ensure data directory for output exists
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)

    if not os.path.exists(csv_path):
        print(f"Error: CSV file not found at '{csv_path}'.\nPlease provide the correct path with --csv or place the file there.")
        sys.exit(2)

    # Load the CSV file
    df = pd.read_csv(csv_path, low_memory=False)

    # Map product names to 4 class labels
    target_products = [
        'Credit reporting, credit repair services, or other personal consumer reports',
        'Debt collection',
        'Consumer Loan',
        'Mortgage'
    ]
    category_mapping = {
        target_products[0]: 0,
        target_products[1]: 1,
        target_products[2]: 2,
        target_products[3]: 3
    }

    # Ensure the Product and narrative columns exist
    if 'Product' not in df.columns:
        print("Error: input CSV does not contain a 'Product' column. Columns found:", ', '.join(df.columns))
        sys.exit(3)
    if 'Consumer complaint narrative' not in df.columns:
        print("Error: input CSV does not contain a 'Consumer complaint narrative' column. Columns found:", ', '.join(df.columns))
        sys.exit(4)

    # Filter rows to keep only these target categories and where narrative exists
    df_filtered = df[df['Product'].isin(target_products)].copy()
    df_filtered = df_filtered.dropna(subset=['Consumer complaint narrative'])
    df_filtered['label'] = df_filtered['Product'].map(category_mapping)

    # Select relevant columns and save
    df_final = df_filtered[['Consumer complaint narrative', 'label']]
    df_final.to_csv(out_path, index=False)

    print(f"Original dataset size: {len(df)} rows")
    print(f"Filtered dataset size: {len(df_final)} rows")
    print(f"Processed data saved to {out_path}")
    print('\nClass distribution:\n', df_filtered['label'].value_counts())


if __name__ == '__main__':
    main()
