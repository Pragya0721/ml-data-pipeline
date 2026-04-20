"""
Predictor Module
Handles ML model loading and inference
"""

import pickle
import numpy as np
import pandas as pd
import logging
from typing import Dict, Any
import time


class Predictor:
    """ML model predictor for fraud detection"""
    
    def __init__(self, model_path: str):
        """
        Initialize predictor
        
        Args:
            model_path: Path to trained model file
        """
        self.model_path = model_path
        self.model = None
        self.logger = logging.getLogger(__name__)
        self.prediction_threshold = 0.5
        self.load_model()
    
    def load_model(self):
        """Load pre-trained model from disk"""
        try:
            with open(self.model_path, 'rb') as f:
                self.model = pickle.load(f)
            self.logger.info(f"Model loaded successfully from {self.model_path}")
        except FileNotFoundError:
            self.logger.error(f"Model file not found: {self.model_path}")
            self._create_dummy_model()
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            self._create_dummy_model()
    
    def _create_dummy_model(self):
        """Create a dummy model for demo purposes"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.datasets import make_classification
        
        self.logger.warning("Creating dummy model for demonstration")
        
        # Create dummy training data
        X, y = make_classification(n_samples=1000, n_features=18, n_informative=10, 
                                   n_redundant=5, random_state=42, weights=[0.99, 0.01])
        
        # Train dummy model
        self.model = RandomForestClassifier(n_estimators=10, random_state=42, n_jobs=-1)
        self.model.fit(X, y)
    
    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Make predictions on transaction data
        
        Args:
            df: Dataframe with feature-engineered data
            
        Returns:
            Dataframe with predictions and probabilities
        """
        self.logger.info(f"Making predictions for {len(df)} transactions")
        
        start_time = time.time()
        
        # Get feature columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        X = df[numeric_cols].values
        
        try:
            # Make predictions
            predictions = self.model.predict(X)
            probabilities = self.model.predict_proba(X)[:, 1]
            
            # Create predictions dataframe
            results_df = df.copy()
            results_df['prediction'] = predictions
            results_df['probability'] = probabilities
            results_df['is_fraud'] = (results_df['probability'] > self.prediction_threshold).astype(int)
            
            # Calculate prediction time
            pred_time = time.time() - start_time
            avg_time_per_pred = pred_time / len(df)
            
            self.logger.info(f"Predictions complete: {len(df)} transactions in {pred_time:.3f}s")
            self.logger.info(f"Average time per prediction: {avg_time_per_pred*1000:.2f}ms")
            self.logger.info(f"Fraud detected: {results_df['is_fraud'].sum()} transactions")
            
            return results_df
        
        except Exception as e:
            self.logger.error(f"Error making predictions: {e}")
            raise
    
    def predict_single(self, transaction: Dict[str, Any]) -> Dict:
        """
        Predict on a single transaction
        
        Args:
            transaction: Dictionary with transaction features
            
        Returns:
            Dictionary with prediction and probability
        """
        # Convert to dataframe
        df = pd.DataFrame([transaction])
        
        # Make prediction
        result = self.predict(df)
        
        return {
            'prediction': int(result['prediction'].iloc[0]),
            'probability': float(result['probability'].iloc[0]),
            'is_fraud': bool(result['is_fraud'].iloc[0])
        }
    
    def set_threshold(self, threshold: float):
        """
        Set prediction threshold for fraud classification
        
        Args:
            threshold: Probability threshold (0-1)
        """
        if 0 <= threshold <= 1:
            self.prediction_threshold = threshold
            self.logger.info(f"Prediction threshold set to {threshold}")
        else:
            self.logger.warning(f"Invalid threshold {threshold}, must be between 0 and 1")
    
    def get_model_info(self) -> Dict:
        """
        Get information about the loaded model
        
        Returns:
            Dictionary with model information
        """
        if self.model is None:
            return {'error': 'No model loaded'}
        
        model_info = {
            'model_type': str(type(self.model).__name__),
            'model_path': self.model_path,
            'threshold': self.prediction_threshold
        }
        
        # Add model-specific info
        if hasattr(self.model, 'n_estimators'):
            model_info['n_estimators'] = self.model.n_estimators
        
        if hasattr(self.model, 'max_depth'):
            model_info['max_depth'] = self.model.max_depth
        
        if hasattr(self.model, 'feature_importances_'):
            model_info['feature_importances'] = self.model.feature_importances_.tolist()
        
        return model_info
    
    def get_performance_metrics(self, y_true: np.ndarray, 
                               predictions: np.ndarray) -> Dict:
        """
        Calculate performance metrics
        
        Args:
            y_true: True labels
            predictions: Predicted labels
            
        Returns:
            Dictionary with metrics
        """
        from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                    f1_score, confusion_matrix, roc_auc_score)
        
        metrics = {
            'accuracy': float(accuracy_score(y_true, predictions)),
            'precision': float(precision_score(y_true, predictions, zero_division=0)),
            'recall': float(recall_score(y_true, predictions, zero_division=0)),
            'f1': float(f1_score(y_true, predictions, zero_division=0))
        }
        
        # Add confusion matrix
        tn, fp, fn, tp = confusion_matrix(y_true, predictions).ravel()
        metrics['confusion_matrix'] = {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        }
        
        return metrics
