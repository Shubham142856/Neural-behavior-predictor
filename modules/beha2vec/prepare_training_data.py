#!/usr/bin/env python3
"""
Prepare Beha2Vec training data from real GA4 dataset

This script:
1. Loads real GA4 data directly from CSV
2. Generates user sequence data in the format Beha2Vec expects
3. Saves to modules/beha2vec/data/output/user_sequences.csv
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Create output directory
beha2vec_output = Path(__file__).parent / "data" / "output"
beha2vec_output.mkdir(parents=True, exist_ok=True)

print("=" * 80)
print("PREPARING BEHA2VEC TRAINING DATA")
print("=" * 80)

print(f"\nOutput directory: {beha2vec_output}")

# Load real GA4 data directly
project_root = Path(__file__).parent.parent.parent
ga4_file = project_root / "data" / "raw" / "GA4_Google_merchendisestore_bigquery.csv"

if not ga4_file.exists():
    print(f"ERROR: GA4 dataset not found at {ga4_file}")
    print("Please ensure data is extracted from e:\\archive (1).zip")
    sys.exit(1)

print(f"\nLoading GA4 data from {ga4_file}...")
try:
    # Load data with error handling
    df = pd.read_csv(ga4_file, nrows=10000, on_bad_lines='skip')
    print(f"Loaded {len(df)} rows from GA4 CSV")
    print(f"Columns: {list(df.columns)}")
except Exception as e:
    print(f"ERROR loading data: {e}")
    sys.exit(1)

# Extract URLs and themes for each user
print("\nExtracting user behavior sequences...")
user_sequences = []

# Try different column name combinations (GA4 exports vary)
url_cols = ['page_location', 'page_path', 'full_page_url', 'url']
title_cols = ['page_title', 'title', 'event_name']
user_cols = ['user_pseudo_id', 'user_id', 'visitor_id']

url_col = next((col for col in url_cols if col in df.columns), None)
title_col = next((col for col in title_cols if col in df.columns), None)
user_col = next((col for col in user_cols if col in df.columns and df[col].notna().sum() > 0), None)

if not user_col:
    print(f"ERROR: No valid user ID column found.")
    print(f"Available columns: {list(df.columns)[:10]}")
    print(f"User ID columns: {[col for col in user_cols if col in df.columns]}")
    sys.exit(1)

if not url_col:
    print(f"ERROR: No URL column found. Available: {list(df.columns)}")
    sys.exit(1)

print(f"Using user column: {user_col} (non-null: {df[user_col].notna().sum()})")
print(f"Using URL column: {url_col}")
print(f"Using title column: {title_col if title_col else 'event_name'}")

# Group by user_id and extract sequences
user_sequences = []
for user_id, group in df.groupby(user_col):
    urls = group[url_col].fillna('unknown').astype(str).str[:100].unique().tolist()[:50]  # Max 50 URLs
    
    # Extract themes/titles if available
    if title_col:
        themes = group[title_col].fillna('view').astype(str).str.lower().str[:20].unique().tolist()[:50]
    else:
        themes = [f'event{i}' for i in range(len(urls))]
    
    if urls and len(urls) > 0:
        user_sequences.append({
            'user_id': str(user_id),
            'url_sequence': '|'.join(urls),
            'theme_sequence': '|'.join(themes),
            'sequence_length': len(urls),
            'timestamp': '2024-01-01'
        })

print(f"Created {len(user_sequences)} user behavior sequences")

if not user_sequences:
    print("ERROR: Could not create any sequences from the data")
    sys.exit(1)

# Save as CSV
df_sequences = pd.DataFrame(user_sequences)
output_csv = beha2vec_output / "user_sequences.csv"

print(f"\nSaving {len(df_sequences)} sequences to {output_csv}")
df_sequences.to_csv(output_csv, index=False)

print(f"\n✓ Successfully created training data:")
print(f"  File: {output_csv}")
print(f"  Rows: {len(df_sequences)}")
print(f"  Columns: {list(df_sequences.columns)}")
print(f"\nSample data:")
print(df_sequences.head(3).to_string())

print("\n" + "=" * 80)
print("✓ READY: You can now run: python train_150epochs.py")
print("=" * 80)

