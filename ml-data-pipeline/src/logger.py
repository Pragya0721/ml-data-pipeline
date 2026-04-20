"""
Logging Module
Handles logging, monitoring, and metrics tracking
"""

import logging
import json
from datetime import datetime
from typing import Dict, Any
from pathlib import Path


class PipelineLogger:
    """Logging and monitoring for ML pipeline"""
    
    def __init__(self, log_file: str = 'logs/pipeline.log'):
        """
        Initialize logger
        
        Args:
            log_file: Path to log file
        """
        self.log_file = log_file
        self.logger = self._setup_logger(log_file)
        self.metrics = {}
    
    def _setup_logger(self, log_file: str) -> logging.Logger:
        """
        Setup logging configuration
        
        Args:
            log_file: Path to log file
            
        Returns:
            Configured logger instance
        """
        # Create logs directory if not exists
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        
        # Create logger
        logger = logging.getLogger('ml_pipeline')
        logger.setLevel(logging.INFO)
        
        # Remove existing handlers
        logger.handlers = []
        
        # File handler
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        logger.addHandler(file_handler)
        logger.addHandler(console_handler)
        
        return logger
    
    def log_pipeline_start(self, config: Dict = None):
        """Log pipeline start event"""
        self.logger.info("="*60)
        self.logger.info("PIPELINE EXECUTION STARTED")
        self.logger.info("="*60)
        
        if config:
            self.logger.info(f"Configuration: {json.dumps(config, indent=2)}")
    
    def log_pipeline_end(self, status: str = 'SUCCESS'):
        """Log pipeline end event"""
        self.logger.info("="*60)
        self.logger.info(f"PIPELINE EXECUTION ENDED - {status}")
        self.logger.info("="*60)
    
    def log_data_ingestion(self, num_records: int, source: str):
        """
        Log data ingestion event
        
        Args:
            num_records: Number of records ingested
            source: Data source
        """
        self.logger.info(f"Data ingestion: {num_records} records from {source}")
        self.metrics['ingested_records'] = num_records
    
    def log_validation(self, is_valid: bool, report: Dict):
        """
        Log data validation event
        
        Args:
            is_valid: Whether validation passed
            report: Validation report
        """
        status = "PASS" if is_valid else "FAIL"
        self.logger.info(f"Data validation: {status}")
        
        if not is_valid:
            self.logger.warning(f"Validation issues: {json.dumps(report, indent=2)}")
    
    def log_preprocessing(self, num_records: int, num_features: int):
        """
        Log preprocessing event
        
        Args:
            num_records: Number of records processed
            num_features: Number of features created
        """
        self.logger.info(f"Preprocessing: {num_records} records, {num_features} features created")
        self.metrics['processed_records'] = num_records
        self.metrics['num_features'] = num_features
    
    def log_prediction(self, num_predictions: int, num_frauds: int, avg_probability: float):
        """
        Log prediction event
        
        Args:
            num_predictions: Total predictions made
            num_frauds: Number of fraud detections
            avg_probability: Average fraud probability
        """
        fraud_rate = (num_frauds / num_predictions * 100) if num_predictions > 0 else 0
        
        self.logger.info(f"Predictions: {num_predictions} total, {num_frauds} frauds ({fraud_rate:.2f}%)")
        self.logger.info(f"Average fraud probability: {avg_probability:.4f}")
        
        self.metrics['total_predictions'] = num_predictions
        self.metrics['frauds_detected'] = num_frauds
        self.metrics['fraud_rate'] = fraud_rate
        self.metrics['avg_fraud_probability'] = avg_probability
    
    def log_storage(self, num_records: int, table: str):
        """
        Log data storage event
        
        Args:
            num_records: Number of records stored
            table: Database table
        """
        self.logger.info(f"Storage: {num_records} records saved to {table}")
    
    def log_performance_metrics(self, metrics: Dict):
        """
        Log performance metrics
        
        Args:
            metrics: Dictionary with metrics
        """
        self.logger.info("Performance Metrics:")
        for metric_name, metric_value in metrics.items():
            if isinstance(metric_value, float):
                self.logger.info(f"  {metric_name}: {metric_value:.4f}")
            else:
                self.logger.info(f"  {metric_name}: {metric_value}")
        
        self.metrics.update(metrics)
    
    def log_error(self, error: Exception, context: str = ""):
        """
        Log error event
        
        Args:
            error: Exception object
            context: Additional context
        """
        self.logger.error(f"Error {context}: {str(error)}")
        self.logger.debug(f"Exception details:", exc_info=True)
    
    def log_warning(self, message: str):
        """
        Log warning
        
        Args:
            message: Warning message
        """
        self.logger.warning(message)
    
    def log_info(self, message: str):
        """
        Log info message
        
        Args:
            message: Info message
        """
        self.logger.info(message)
    
    def get_metrics_summary(self) -> Dict:
        """
        Get summary of all logged metrics
        
        Returns:
            Dictionary with metrics summary
        """
        summary = {
            'timestamp': datetime.now().isoformat(),
            'log_file': self.log_file,
            'metrics': self.metrics
        }
        
        return summary
    
    def save_metrics(self, output_file: str):
        """
        Save metrics to JSON file
        
        Args:
            output_file: Path to output file
        """
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        summary = self.get_metrics_summary()
        
        with open(output_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        self.logger.info(f"Metrics saved to {output_file}")
