"""
Data Loader for GA4 Google Merchandise Store Dataset

Loads real user interaction data from: data/raw/GA4_Google_merchendisestore_bigquery.csv

Features:
- Load raw GA4 data
- Preprocess events by user
- Extract behavioral features
- Create train/val/test splits
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Any
from loguru import logger
from datetime import datetime


class GA4DataLoader:
    """Load and preprocess GA4 dataset."""
    
    def __init__(self, data_dir: str = "data", chunksize: int = 5000):
        """Initialize data loader.
        
        Args:
            data_dir: Root data directory
            chunksize: Rows to read per chunk (for memory efficiency with 2GB file)
        """
        self.data_dir = Path(data_dir)
        self.raw_file = self.data_dir / "raw" / "GA4_Google_merchendisestore_bigquery.csv"
        self.chunksize = chunksize
        self.data: pd.DataFrame = None
        
        if not self.raw_file.exists():
            raise FileNotFoundError(f"Dataset not found at {self.raw_file}")
        
        logger.info(f"GA4DataLoader initialized, data path: {self.raw_file}")
    
    def load_data(self, nrows: int = None, sample: bool = False) -> pd.DataFrame:
        """Load raw GA4 data.
        
        Args:
            nrows: Number of rows to load (None = all)
            sample: If True, load random sample
        
        Returns:
            DataFrame with raw GA4 data
        """
        logger.info(f"Loading GA4 data from {self.raw_file}...")
        
        try:
            # For large files, specify relevant dtypes to speed up loading
            # Note: GA4 data uses user_pseudo_id instead of user_id
            dtype_dict = {
                'event_date': 'str',
                'event_timestamp': 'int64',
                'event_name': 'str',
                'user_pseudo_id': 'str',
                'device_category': 'str',
                'device_operating_system': 'str',
                'geo_country': 'str',
                'page_title': 'str',
                'page_location': 'str',
                'traffic_source': 'str',
                'event_value_in_usd': 'float32',
                'ecommerce_total_item_quantity': 'float32',
                'ecommerce_purchase_revenue_in_usd': 'float32'
            }
            
            # Try to load only relevant columns
            try:
                df = pd.read_csv(
                    self.raw_file,
                    nrows=nrows,
                    dtype=dtype_dict,
                    usecols=list(dtype_dict.keys())
                )
            except Exception as e:
                logger.warning(f"Failed to load with specific columns: {e}, loading all columns...")
                df = pd.read_csv(self.raw_file, nrows=nrows)
                # Ensure user_pseudo_id is present for further processing
                if 'user_pseudo_id' not in df.columns and 'user_id' in df.columns:
                    df['user_pseudo_id'] = df['user_id']
                elif 'user_pseudo_id' not in df.columns:
                    logger.error("Neither user_id nor user_pseudo_id found in dataset")
                    raise KeyError("No user identifier column found")
            
            logger.info(f"Loaded {len(df)} rows, shape: {df.shape}")
            
            if sample and len(df) > 10000:
                df = df.sample(n=10000, random_state=42)
                logger.info(f"Sampled to {len(df)} rows for faster processing")
            
            self.data = df
            return df
        
        except Exception as e:
            logger.error(f"Failed to load data: {e}")
            raise
    
    def preprocess_events(self, df: pd.DataFrame, min_events: int = 2) -> pd.DataFrame:
        """Preprocess raw events.
        
        Args:
            df: Raw GA4 data
            min_events: Minimum events per user to include
        
        Returns:
            Preprocessed DataFrame
        """
        logger.info("Preprocessing events...")
        
        # Ensure user identifier column exists
        if 'user_pseudo_id' not in df.columns and 'user_id' in df.columns:
            df['user_pseudo_id'] = df['user_id']
        
        # Remove rows with missing user_id or event_name
        df = df.dropna(subset=['user_pseudo_id', 'event_name'])
        
        # Filter users with at least min_events
        user_counts = df.groupby('user_pseudo_id').size()
        valid_users = user_counts[user_counts >= min_events].index
        df = df[df['user_pseudo_id'].isin(valid_users)]
        
        # Fill missing values
        df['page_title'] = df['page_title'].fillna('Unknown Page')
        df['page_location'] = df['page_location'].fillna('Unknown URL')
        df['device_category'] = df['device_category'].fillna('Unknown Device')
        df['geo_country'] = df['geo_country'].fillna('Unknown Country')
        df['event_value_in_usd'] = df['event_value_in_usd'].fillna(0.0)
        
        # Sort by user and timestamp
        df = df.sort_values(['user_pseudo_id', 'event_timestamp'])
        
        logger.info(f"Preprocessed: {len(df)} events, {df['user_pseudo_id'].nunique()} unique users")
        
        return df
    
    def extract_features(self, df: pd.DataFrame, max_events: int = 50) -> List[Dict[str, Any]]:
        """Extract features per user behavior sequence.
        
        Args:
            df: Preprocessed events
            max_events: Max events per sequence
        
        Returns:
            List of user sequences with features
        """
        logger.info("Extracting user behavior sequences...")
        
        sequences = []
        
        for user_id, user_data in df.groupby('user_pseudo_id'):
            events = user_data.head(max_events).to_dict('records')
            
            if len(events) < 2:
                continue
            
            # Extract sequence features
            seq_features = {
                'user_id': user_id,
                'num_events': len(events),
                'avg_event_value': float(user_data['event_value_in_usd'].mean()),
                'total_value': float(user_data['event_value_in_usd'].sum()),
                'event_types': list(user_data['event_name'].unique()),
                'devices': list(user_data['device_category'].unique()),
                'countries': list(user_data['geo_country'].unique()),
                'pages': [e['page_title'] for e in events],
                'urls': [e['page_location'] for e in events],
                'events': events
            }
            
            sequences.append(seq_features)
        
        logger.info(f"Extracted {len(sequences)} user sequences")
        
        return sequences
    
    def create_splits(self, sequences: List[Dict], train_ratio: float = 0.7,
                     val_ratio: float = 0.15, test_ratio: float = 0.15) -> Tuple:
        """Create train/val/test splits.
        
        Args:
            sequences: List of user sequences
            train_ratio: Training set proportion
            val_ratio: Validation set proportion
            test_ratio: Test set proportion
        
        Returns:
            (train_seqs, val_seqs, test_seqs)
        """
        logger.info(f"Creating splits: train={train_ratio}, val={val_ratio}, test={test_ratio}")
        
        n = len(sequences)
        indices = np.random.permutation(n)
        
        train_end = int(train_ratio * n)
        val_end = train_end + int(val_ratio * n)
        
        train_indices = indices[:train_end]
        val_indices = indices[train_end:val_end]
        test_indices = indices[val_end:]
        
        train_seqs = [sequences[i] for i in train_indices]
        val_seqs = [sequences[i] for i in val_indices]
        test_seqs = [sequences[i] for i in test_indices]
        
        logger.info(f"Train: {len(train_seqs)}, Val: {len(val_seqs)}, Test: {len(test_seqs)}")
        
        return train_seqs, val_seqs, test_seqs
    
    def save_processed_data(self, sequences: List[Dict], split_name: str):
        """Save processed data to JSON for later use.
        
        Args:
            sequences: User sequences
            split_name: 'train', 'val', or 'test'
        """
        import json
        
        output_dir = self.data_dir / "google_merch_store" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_file = output_dir / f"{split_name}.jsonl"
        
        with open(output_file, 'w') as f:
            for seq in sequences:
                f.write(json.dumps(seq) + '\n')
        
        logger.info(f"Saved {len(sequences)} sequences to {output_file}")
    
    def load_processed_data(self, split_name: str) -> List[Dict]:
        """Load preprocessed data.
        
        Args:
            split_name: 'train', 'val', or 'test'
        
        Returns:
            List of user sequences
        """
        import json
        
        input_file = self.data_dir / "google_merch_store" / "processed" / f"{split_name}.jsonl"
        
        if not input_file.exists():
            raise FileNotFoundError(f"Processed data not found: {input_file}")
        
        sequences = []
        with open(input_file, 'r') as f:
            for line in f:
                sequences.append(json.loads(line))
        
        logger.info(f"Loaded {len(sequences)} sequences from {input_file}")
        
        return sequences


# Convenience functions
def load_ga4_data(data_dir: str = "data", nrows: int = None, sample: bool = False) -> pd.DataFrame:
    """Quick function to load GA4 data."""
    loader = GA4DataLoader(data_dir)
    return loader.load_data(nrows=nrows, sample=sample)


def prepare_training_data(data_dir: str = "data", nrows: int = None) -> Tuple:
    """Prepare full training pipeline.
    
    Returns:
        (train_seqs, val_seqs, test_seqs)
    """
    loader = GA4DataLoader(data_dir)
    
    # Load and preprocess
    raw_data = loader.load_data(nrows=nrows)
    processed_data = loader.preprocess_events(raw_data)
    
    # Extract features
    sequences = loader.extract_features(processed_data)
    
    # Create splits
    train_seqs, val_seqs, test_seqs = loader.create_splits(sequences)
    
    # Save processed data
    loader.save_processed_data(train_seqs, 'train')
    loader.save_processed_data(val_seqs, 'val')
    loader.save_processed_data(test_seqs, 'test')
    
    return train_seqs, val_seqs, test_seqs
