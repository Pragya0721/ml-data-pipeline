"""
Data Pipeline Module
Handles data ingestion, validation, and quality checks
"""

import pandas as pd
import sqlite3
import logging
from typing import Optional, Dict, Tuple
from pathlib import Path


class DataPipeline:
    """Data ingestion and validation pipeline"""
    
    def __init__(self, db_path: str = 'data/pipeline.db'):
        """
        Initialize DataPipeline
        
        Args:
            db_path: Path to SQLite database
        """
        self.db_path = db_path
        self.connection = None
        self.logger = logging.getLogger(__name__)
        self._init_db()
    
    def _init_db(self):
        """Initialize database and schema"""
        self.connection = sqlite3.connect(self.db_path)
        
        # Create predictions table if not exists
        cursor = self.connection.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                merchant TEXT,
                amount REAL,
                timestamp INTEGER,
                country TEXT,
                prediction INTEGER,
                probability REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        self.connection.commit()
    
    def validate_schema(self, df: pd.DataFrame, required_cols: list = None) -> Tuple[bool, Dict]:
        """
        Validate data schema
        
        Args:
            df: Input dataframe
            required_cols: List of required columns
            
        Returns:
            Tuple of (is_valid, validation_report)
        """
        if required_cols is None:
            required_cols = ['user_id', 'merchant', 'amount', 'timestamp', 'country']
        
        report = {
            'missing_columns': [],
            'has_nulls': {},
            'invalid_types': [],
            'is_valid': True
        }
        
        # Check required columns
        missing = set(required_cols) - set(df.columns)
        if missing:
            report['missing_columns'] = list(missing)
            report['is_valid'] = False
            self.logger.error(f"Missing columns: {missing}")
        
        # Check for null values
        for col in df.columns:
            null_count = df[col].isnull().sum()
            null_pct = null_count / len(df) * 100
            report['has_nulls'][col] = {'count': int(null_count), 'percentage': float(null_pct)}
            
            if null_pct > 20:  # Warn if > 20% nulls
                self.logger.warning(f"Column {col} has {null_pct:.1f}% null values")
        
        # Check data types
        expected_types = {
            'user_id': 'integer',
            'merchant': 'object',
            'amount': 'numeric',
            'timestamp': 'integer',
            'country': 'object'
        }
        
        for col, expected_type in expected_types.items():
            if col in df.columns:
                if expected_type == 'numeric':
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        report['invalid_types'].append(col)
                        report['is_valid'] = False
        
        return report['is_valid'], report
    
    def handle_missing_values(self, df: pd.DataFrame, strategy: str = 'forward_fill') -> pd.DataFrame:
        """
        Handle missing values in dataframe
        
        Args:
            df: Input dataframe
            strategy: Strategy for handling ('forward_fill', 'drop', 'mean', 'median')
            
        Returns:
            Dataframe with missing values handled
        """
        df_clean = df.copy()
        
        before_count = df_clean.isnull().sum().sum()
        
        if strategy == 'forward_fill':
            df_clean = df_clean.fillna(method='ffill')
            df_clean = df_clean.fillna(method='bfill')
        elif strategy == 'drop':
            df_clean = df_clean.dropna()
        elif strategy == 'mean':
            numeric_cols = df_clean.select_dtypes(include=['number']).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
        elif strategy == 'median':
            numeric_cols = df_clean.select_dtypes(include=['number']).columns
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        
        after_count = df_clean.isnull().sum().sum()
        self.logger.info(f"Missing values handled: {before_count} -> {after_count}")
        
        return df_clean
    
    def detect_outliers(self, df: pd.DataFrame, column: str = 'amount', threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect outliers using z-score method
        
        Args:
            df: Input dataframe
            column: Column to check for outliers
            threshold: Z-score threshold (default 3.0)
            
        Returns:
            Dataframe with outlier flag
        """
        from scipy import stats
        
        df_check = df.copy()
        z_scores = np.abs(stats.zscore(df_check[column]))
        df_check['is_outlier'] = z_scores > threshold
        
        outlier_count = df_check['is_outlier'].sum()
        self.logger.info(f"Detected {outlier_count} outliers in {column} (threshold={threshold})")
        
        return df_check
    
    def process_batch(self, csv_file: str) -> pd.DataFrame:
        """
        Process a batch of transaction data
        
        Args:
            csv_file: Path to CSV file
            
        Returns:
            Processed dataframe
        """
        self.logger.info(f"Starting batch processing: {csv_file}")
        
        try:
            # Load data
            df = pd.read_csv(csv_file)
            self.logger.info(f"Loaded {len(df)} records")
            
            # Validate schema
            is_valid, report = self.validate_schema(df)
            self.logger.info(f"Schema validation: {'PASS' if is_valid else 'FAIL'}")
            
            if not is_valid:
                self.logger.warning(f"Validation report: {report}")
            
            # Handle missing values
            df = self.handle_missing_values(df, strategy='forward_fill')
            
            # Remove duplicates
            df_clean = df.drop_duplicates()
            self.logger.info(f"Removed {len(df) - len(df_clean)} duplicate records")
            
            self.logger.info(f"Batch processing complete: {len(df_clean)} records")
            
            return df_clean
        
        except Exception as e:
            self.logger.error(f"Error processing batch: {e}")
            raise
    
    def save_predictions(self, predictions_df: pd.DataFrame):
        """
        Save predictions to database
        
        Args:
            predictions_df: Dataframe with predictions
        """
        try:
            predictions_df.to_sql('predictions', self.connection, if_exists='append', index=False)
            self.connection.commit()
            self.logger.info(f"Saved {len(predictions_df)} predictions to database")
        except Exception as e:
            self.logger.error(f"Error saving predictions: {e}")
            raise
    
    def get_pipeline_stats(self) -> Dict:
        """
        Get pipeline statistics
        
        Returns:
            Dictionary with statistics
        """
        cursor = self.connection.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM predictions')
        total_predictions = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM predictions WHERE prediction = 1')
        fraud_count = cursor.fetchone()[0]
        
        cursor.execute('SELECT AVG(probability) FROM predictions WHERE prediction = 1')
        avg_fraud_prob = cursor.fetchone()[0]
        
        stats = {
            'total_predictions': total_predictions,
            'fraud_detected': fraud_count,
            'fraud_rate': fraud_count / total_predictions if total_predictions > 0 else 0,
            'avg_fraud_probability': avg_fraud_prob or 0.0
        }
        
        return stats
    
    def close(self):
        """Close database connection"""
        if self.connection:
            self.connection.close()
            self.logger.info("Database connection closed")
    
    def __del__(self):
        """Cleanup"""
        self.close()
