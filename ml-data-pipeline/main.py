"""
Main Execution Script
Complete end-to-end ML data pipeline for fraud detection
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from data_pipeline import DataPipeline
from preprocessor import FeaturePreprocessor
from predictor import Predictor
from logger import PipelineLogger
from utils import ConfigLoader, DataValidator, DummyDataGenerator, PerformanceMonitor


def main():
    """Main execution pipeline"""
    
    # Parse arguments
    parser = argparse.ArgumentParser(description='ML Data Pipeline for Fraud Detection')
    parser.add_argument('--input', type=str, default='data/raw_stream/sample_transactions.csv',
                       help='Input CSV file')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Configuration file')
    parser.add_argument('--generate-sample', action='store_true',
                       help='Generate sample data if input not found')
    args = parser.parse_args()
    
    # Setup
    Path('logs').mkdir(exist_ok=True)
    Path('data/processed').mkdir(parents=True, exist_ok=True)
    
    logger = PipelineLogger()
    logger.log_pipeline_start({'input': args.input, 'timestamp': datetime.now().isoformat()})
    
    monitor = PerformanceMonitor()
    
    try:
        # Step 1: Data Ingestion
        print("\n" + "="*60)
        print("STEP 1: DATA INGESTION")
        print("="*60)
        
        # Generate sample data if needed
        if args.generate_sample or not Path(args.input).exists():
            print(f"Generating sample transaction data...")
            data = DummyDataGenerator.generate_transactions(1000)
            Path(args.input).parent.mkdir(parents=True, exist_ok=True)
            data.to_csv(args.input, index=False)
            print(f"✓ Sample data created: {args.input}")
            logger.log_info(f"Generated sample data with 1000 transactions")
        
        # Load data
        print(f"Loading data from {args.input}...")
        df_raw = pd.read_csv(args.input)
        print(f"✓ Loaded {len(df_raw)} transactions")
        logger.log_data_ingestion(len(df_raw), args.input)
        
        # Step 2: Data Validation
        print("\n" + "="*60)
        print("STEP 2: DATA VALIDATION")
        print("="*60)
        
        pipeline = DataPipeline()
        is_valid, report = pipeline.validate_schema(df_raw)
        print(f"Schema validation: {'PASS' if is_valid else 'FAIL'}")
        
        if not is_valid:
            print(f"Issues: {report}")
        
        logger.log_validation(is_valid, report)
        
        # Get data quality score
        quality_score = DataValidator.get_data_quality_score(df_raw)
        print(f"Data quality score: {quality_score:.2%}")
        
        # Step 3: Data Preprocessing
        print("\n" + "="*60)
        print("STEP 3: DATA PREPROCESSING")
        print("="*60)
        
        df_clean = pipeline.process_batch(args.input)
        print(f"✓ Cleaned data: {len(df_clean)} records")
        
        # Step 4: Feature Engineering
        print("\n" + "="*60)
        print("STEP 4: FEATURE ENGINEERING")
        print("="*60)
        
        preprocessor = FeaturePreprocessor()
        df_features = preprocessor.engineer_features(df_clean)
        
        # Select features for model
        feature_cols = [col for col in df_features.columns 
                       if col not in ['user_id', 'merchant', 'country', 'timestamp', 'datetime']]
        print(f"✓ Created {len(feature_cols)} features")
        logger.log_preprocessing(len(df_features), len(feature_cols))
        
        # Step 5: Model Inference
        print("\n" + "="*60)
        print("STEP 5: MODEL INFERENCE")
        print("="*60)
        
        predictor = Predictor('models/fraud_classifier_v1.pkl')
        predictions = predictor.predict(df_features)
        
        num_frauds = predictions['is_fraud'].sum()
        fraud_rate = (num_frauds / len(predictions) * 100) if len(predictions) > 0 else 0
        avg_prob = predictions['probability'].mean()
        
        print(f"✓ Predictions complete")
        print(f"  Total transactions: {len(predictions)}")
        print(f"  Frauds detected: {num_frauds} ({fraud_rate:.2f}%)")
        print(f"  Avg fraud probability: {avg_prob:.4f}")
        
        logger.log_prediction(len(predictions), num_frauds, avg_prob)
        
        # Step 6: Storage
        print("\n" + "="*60)
        print("STEP 6: STORAGE")
        print("="*60)
        
        # Save predictions to CSV
        output_cols = ['user_id', 'merchant', 'amount', 'timestamp', 'country', 
                      'prediction', 'probability', 'is_fraud']
        output_df = predictions[output_cols]
        output_path = 'data/processed/predictions.csv'
        output_df.to_csv(output_path, index=False)
        print(f"✓ Predictions saved to {output_path}")
        
        # Save to database
        pipeline.save_predictions(predictions[output_cols])
        logger.log_storage(len(predictions), 'predictions')
        
        # Step 7: Pipeline Statistics
        print("\n" + "="*60)
        print("STEP 7: PIPELINE STATISTICS")
        print("="*60)
        
        stats = pipeline.get_pipeline_stats()
        print(f"Pipeline Statistics:")
        print(f"  Total predictions: {stats['total_predictions']}")
        print(f"  Frauds detected: {stats['fraud_detected']}")
        print(f"  Fraud rate: {stats['fraud_rate']:.2%}")
        print(f"  Avg fraud probability: {stats['avg_fraud_probability']:.4f}")
        
        logger.log_performance_metrics(stats)
        
        # Step 8: Summary
        print("\n" + "="*60)
        print("EXECUTION SUMMARY")
        print("="*60)
        
        print(f"\n✓ Pipeline completed successfully!")
        print(f"\nKey Results:")
        print(f"  Input records: {len(df_raw)}")
        print(f"  Processed records: {len(df_features)}")
        print(f"  Quality score: {quality_score:.2%}")
        print(f"  Features engineered: {len(feature_cols)}")
        print(f"  Predictions made: {len(predictions)}")
        print(f"  Frauds detected: {num_frauds} ({fraud_rate:.2f}%)")
        
        print(f"\nOutput Files:")
        print(f"  Predictions: data/processed/predictions.csv")
        print(f"  Database: data/pipeline.db")
        print(f"  Logs: logs/pipeline.log")
        
        # Save metrics to JSON
        logger.save_metrics('logs/metrics.json')
        print(f"  Metrics: logs/metrics.json")
        
        # Close connections
        pipeline.close()
        
        logger.log_pipeline_end('SUCCESS')
        
        return True
    
    except Exception as e:
        print(f"\n✗ Error: {e}")
        logger.log_error(e, context="during pipeline execution")
        logger.log_pipeline_end('FAILED')
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nPipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        sys.exit(1)
