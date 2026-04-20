"""
Feature Preprocessing Module
Handles feature engineering and data transformation
"""

import pandas as pd
import numpy as np
import logging
from datetime import datetime
from typing import Optional


class FeaturePreprocessor:
    """Feature engineering and preprocessing"""
    
    def __init__(self):
        """Initialize preprocessor"""
        self.logger = logging.getLogger(__name__)
        self.scaler_params = {}
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from raw transaction data
        
        Args:
            df: Input dataframe with raw transaction data
            
        Returns:
            Dataframe with engineered features
        """
        self.logger.info("Starting feature engineering")
        
        df_features = df.copy()
        
        # Temporal features
        df_features = self._create_temporal_features(df_features)
        
        # Amount-based features
        df_features = self._create_amount_features(df_features)
        
        # User-based features (aggregate statistics)
        df_features = self._create_user_features(df_features)
        
        # Merchant-based features
        df_features = self._create_merchant_features(df_features)
        
        # Interaction features
        df_features = self._create_interaction_features(df_features)
        
        self.logger.info(f"Feature engineering complete: {df_features.shape[1]} features created")
        
        return df_features
    
    def _create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create temporal features from timestamp"""
        df_temp = df.copy()
        
        # Convert timestamp to datetime if needed
        df_temp['datetime'] = pd.to_datetime(df_temp['timestamp'], unit='s')
        
        # Extract temporal features
        df_temp['hour'] = df_temp['datetime'].dt.hour
        df_temp['day_of_week'] = df_temp['datetime'].dt.dayofweek  # 0=Monday, 6=Sunday
        df_temp['day_of_month'] = df_temp['datetime'].dt.day
        df_temp['month'] = df_temp['datetime'].dt.month
        df_temp['is_weekend'] = (df_temp['day_of_week'] >= 5).astype(int)
        df_temp['is_night'] = ((df_temp['hour'] >= 22) | (df_temp['hour'] < 6)).astype(int)
        
        # Drop original datetime column
        df_temp = df_temp.drop('datetime', axis=1)
        
        self.logger.debug("Temporal features created")
        return df_temp
    
    def _create_amount_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create amount-based features"""
        df_amount = df.copy()
        
        # Amount normalization
        mean_amount = df_amount['amount'].mean()
        std_amount = df_amount['amount'].std()
        
        df_amount['amount_normalized'] = (df_amount['amount'] - mean_amount) / (std_amount + 1e-8)
        df_amount['amount_zscore'] = np.abs(df_amount['amount_normalized'])
        df_amount['amount_log'] = np.log1p(df_amount['amount'])
        
        # Amount bins
        df_amount['amount_bin'] = pd.cut(df_amount['amount'], 
                                        bins=[0, 10, 50, 100, 500, float('inf')],
                                        labels=[0, 1, 2, 3, 4]).astype(int)
        
        # Extreme amount detection
        df_amount['is_high_amount'] = (df_amount['amount'] > mean_amount + 2*std_amount).astype(int)
        
        self.logger.debug("Amount features created")
        return df_amount
    
    def _create_user_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create user-based features"""
        df_user = df.copy()
        
        # User transaction count
        user_counts = df_user['user_id'].value_counts()
        df_user['user_transaction_count'] = df_user['user_id'].map(user_counts)
        
        # User average amount
        user_avg_amount = df_user.groupby('user_id')['amount'].transform('mean')
        df_user['user_avg_amount'] = user_avg_amount
        
        # User standard deviation of amount
        user_std_amount = df_user.groupby('user_id')['amount'].transform('std')
        df_user['user_std_amount'] = user_std_amount.fillna(0)
        
        # Amount deviation from user average
        df_user['amount_deviation'] = np.abs(df_user['amount'] - df_user['user_avg_amount'])
        
        # User unique merchants
        user_unique_merchants = df_user.groupby('user_id')['merchant'].transform('nunique')
        df_user['user_unique_merchants'] = user_unique_merchants
        
        self.logger.debug("User features created")
        return df_user
    
    def _create_merchant_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create merchant-based features"""
        df_merchant = df.copy()
        
        # Merchant transaction count
        merchant_counts = df_merchant['merchant'].value_counts()
        df_merchant['merchant_transaction_count'] = df_merchant['merchant'].map(merchant_counts)
        
        # Merchant average amount
        merchant_avg_amount = df_merchant.groupby('merchant')['amount'].transform('mean')
        df_merchant['merchant_avg_amount'] = merchant_avg_amount
        
        # Merchant unique users
        merchant_unique_users = df_merchant.groupby('merchant')['user_id'].transform('nunique')
        df_merchant['merchant_unique_users'] = merchant_unique_users
        
        # Merchant popularity (0=rare, 1=common)
        df_merchant['merchant_popularity'] = (df_merchant['merchant_transaction_count'] > 100).astype(int)
        
        self.logger.debug("Merchant features created")
        return df_merchant
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features"""
        df_interact = df.copy()
        
        # User-Merchant combination frequency
        user_merchant_counts = df_interact.groupby(['user_id', 'merchant']).size().reset_index(name='user_merchant_count')
        df_interact = df_interact.merge(user_merchant_counts, on=['user_id', 'merchant'], how='left')
        df_interact['user_merchant_count'] = df_interact['user_merchant_count'].fillna(0)
        
        # Is new user-merchant combination
        df_interact['is_new_user_merchant'] = (df_interact['user_merchant_count'] == 1).astype(int)
        
        # Country-user combination
        country_user_counts = df_interact.groupby(['user_id', 'country']).size().reset_index(name='user_country_count')
        df_interact = df_interact.merge(country_user_counts, on=['user_id', 'country'], how='left')
        df_interact['user_country_count'] = df_interact['user_country_count'].fillna(0)
        
        self.logger.debug("Interaction features created")
        return df_interact
    
    def normalize_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize numerical features
        
        Args:
            df: Input dataframe
            
        Returns:
            Dataframe with normalized features
        """
        df_norm = df.copy()
        
        numeric_cols = df_norm.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            min_val = df_norm[col].min()
            max_val = df_norm[col].max()
            
            if max_val - min_val != 0:
                df_norm[col] = (df_norm[col] - min_val) / (max_val - min_val)
            else:
                df_norm[col] = 0
        
        self.logger.info(f"Normalized {len(numeric_cols)} features")
        return df_norm
    
    def select_features(self, df: pd.DataFrame, 
                       feature_columns: list = None) -> pd.DataFrame:
        """
        Select relevant features for model
        
        Args:
            df: Input dataframe
            feature_columns: List of feature columns to keep
            
        Returns:
            Dataframe with selected features
        """
        if feature_columns is None:
            feature_columns = [
                'amount', 'hour', 'day_of_week', 'is_weekend', 'is_night',
                'amount_normalized', 'amount_zscore', 'is_high_amount',
                'user_transaction_count', 'user_avg_amount', 'user_std_amount',
                'amount_deviation', 'user_unique_merchants',
                'merchant_transaction_count', 'merchant_popularity',
                'user_merchant_count', 'is_new_user_merchant',
                'user_country_count'
            ]
        
        # Select available columns
        available_cols = [col for col in feature_columns if col in df.columns]
        
        self.logger.info(f"Selected {len(available_cols)} features for modeling")
        
        return df[available_cols]
