"""
Utility Functions Module
Helper functions for pipeline operations
"""

import yaml
import json
import pandas as pd
import numpy as np
from typing import Dict, Any


class ConfigLoader:
    """Load and manage configuration"""
    
    @staticmethod
    def load_yaml(filepath: str) -> Dict:
        """
        Load YAML configuration file
        
        Args:
            filepath: Path to YAML file
            
        Returns:
            Dictionary with configuration
        """
        with open(filepath, 'r') as f:
            config = yaml.safe_load(f)
        return config
    
    @staticmethod
    def load_json(filepath: str) -> Dict:
        """
        Load JSON configuration file
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            Dictionary with configuration
        """
        with open(filepath, 'r') as f:
            config = json.load(f)
        return config
    
    @staticmethod
    def get_default_config() -> Dict:
        """
        Get default configuration
        
        Returns:
            Dictionary with default configuration
        """
        return {
            'pipeline': {
                'batch_size': 1000,
                'validation': {
                    'missing_value_threshold': 0.1,
                    'outlier_std_threshold': 3.0
                }
            },
            'features': {
                'temporal_features': True,
                'statistical_features': True,
                'interaction_features': True
            },
            'model': {
                'model_path': 'models/fraud_classifier_v1.pkl',
                'threshold': 0.5
            },
            'logging': {
                'level': 'INFO',
                'file': 'logs/pipeline.log'
            }
        }


class DataValidator:
    """Validate and check data quality"""
    
    @staticmethod
    def check_data_types(df: pd.DataFrame, expected_types: Dict[str, str]) -> Dict:
        """
        Check if data types match expected types
        
        Args:
            df: Input dataframe
            expected_types: Dictionary of column: expected_type
            
        Returns:
            Dictionary with validation results
        """
        results = {'valid': True, 'mismatches': []}
        
        for col, expected_type in expected_types.items():
            if col not in df.columns:
                results['mismatches'].append(f"Column {col} not found")
                results['valid'] = False
                continue
            
            actual_type = str(df[col].dtype)
            
            if expected_type == 'numeric':
                if not pd.api.types.is_numeric_dtype(df[col]):
                    results['mismatches'].append(f"Column {col}: expected numeric, got {actual_type}")
                    results['valid'] = False
            elif expected_type == 'string':
                if not pd.api.types.is_object_dtype(df[col]):
                    results['mismatches'].append(f"Column {col}: expected object, got {actual_type}")
                    results['valid'] = False
        
        return results
    
    @staticmethod
    def get_data_quality_score(df: pd.DataFrame) -> float:
        """
        Calculate data quality score (0-1)
        
        Args:
            df: Input dataframe
            
        Returns:
            Quality score between 0 and 1
        """
        if df.shape[0] == 0:
            return 0.0
        
        # Calculate null percentage
        null_pct = df.isnull().sum().sum() / (df.shape[0] * df.shape[1])
        
        # Calculate duplicate percentage
        dup_pct = len(df[df.duplicated()]) / df.shape[0]
        
        # Quality score = 1 - (null_pct + dup_pct) / 2
        quality_score = 1 - (null_pct + dup_pct) / 2
        
        return max(0, min(quality_score, 1))


class DataExporter:
    """Export data in various formats"""
    
    @staticmethod
    def to_csv(df: pd.DataFrame, filepath: str, **kwargs):
        """Export dataframe to CSV"""
        df.to_csv(filepath, index=False, **kwargs)
    
    @staticmethod
    def to_json(df: pd.DataFrame, filepath: str, **kwargs):
        """Export dataframe to JSON"""
        df.to_json(filepath, orient='records', **kwargs)
    
    @staticmethod
    def to_parquet(df: pd.DataFrame, filepath: str, **kwargs):
        """Export dataframe to Parquet"""
        try:
            df.to_parquet(filepath, index=False, **kwargs)
        except ImportError:
            print("Parquet support requires pyarrow: pip install pyarrow")
    
    @staticmethod
    def to_sql(df: pd.DataFrame, table_name: str, connection):
        """Export dataframe to SQL"""
        df.to_sql(table_name, connection, if_exists='append', index=False)


class PerformanceMonitor:
    """Monitor pipeline performance"""
    
    def __init__(self):
        """Initialize monitor"""
        self.metrics = {}
    
    def record_metric(self, name: str, value: Any):
        """
        Record a metric
        
        Args:
            name: Metric name
            value: Metric value
        """
        self.metrics[name] = value
    
    def get_summary(self) -> Dict:
        """Get summary of all metrics"""
        return self.metrics.copy()
    
    def calculate_throughput(self, num_records: int, time_seconds: float) -> float:
        """
        Calculate throughput (records/second)
        
        Args:
            num_records: Number of records processed
            time_seconds: Time taken in seconds
            
        Returns:
            Throughput in records/second
        """
        if time_seconds == 0:
            return 0
        return num_records / time_seconds
    
    def calculate_latency(self, time_seconds: float, num_records: int) -> float:
        """
        Calculate latency (milliseconds per record)
        
        Args:
            time_seconds: Time taken in seconds
            num_records: Number of records processed
            
        Returns:
            Latency in milliseconds
        """
        if num_records == 0:
            return 0
        return (time_seconds / num_records) * 1000


class DummyDataGenerator:
    """Generate dummy data for testing"""
    
    @staticmethod
    def generate_transactions(n: int = 100) -> pd.DataFrame:
        """
        Generate dummy transaction data
        
        Args:
            n: Number of transactions
            
        Returns:
            Dataframe with dummy transactions
        """
        np.random.seed(42)
        
        users = np.random.randint(1, 50, n)
        merchants = np.random.choice(
            ['Amazon', 'Local Cafe', 'Gas Station', 'Grocery', 'Pharmacy', 
             'Electronics', 'Restaurant', 'Hotel', 'Unknown Shop', 'Retail'],
            n
        )
        amounts = np.random.exponential(50, n)
        timestamps = np.arange(1620000000, 1620000000 + n * 100, 100)
        countries = np.random.choice(['US', 'IN', 'UK', 'CA', 'AU', 'CN'], n)
        
        # Inject some fraud (5% fraud rate)
        fraud_indices = np.random.choice(n, int(n * 0.05), replace=False)
        amounts[fraud_indices] *= np.random.uniform(5, 20, len(fraud_indices))
        merchants[fraud_indices] = 'Unknown Shop'
        
        df = pd.DataFrame({
            'user_id': users,
            'merchant': merchants,
            'amount': amounts,
            'timestamp': timestamps,
            'country': countries
        })
        
        return df
