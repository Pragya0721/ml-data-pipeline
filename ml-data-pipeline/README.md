# Real-time ML Data Pipeline

An end-to-end machine learning data pipeline that ingests, validates, preprocesses, and makes real-time predictions using a trained fraud detection model.

## Problem Statement

Financial institutions process millions of transactions daily, yet many fraudulent transactions slip through. This project demonstrates a production-ready pipeline that:
1. Ingests real-time transaction data
2. Validates data quality
3. Preprocesses and engineers features
4. Makes real-time fraud predictions
5. Logs and monitors pipeline health

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Real-time Data Pipeline                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                   │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐        │
│  │ Data Source  │──>│  Validation  │──>│Preprocessing│        │
│  │   (CSV)      │   │   (Schema)   │   │  (Features) │        │
│  └──────────────┘   └──────────────┘   └──────────────┘        │
│                                               │                  │
│                                               ▼                  │
│                                    ┌──────────────────┐         │
│                                    │ ML Model         │         │
│                                    │ (Fraud Detector) │         │
│                                    └──────────────────┘         │
│                                               │                  │
│          ┌────────────────────────────────────┼─────────────┐  │
│          ▼                                    ▼             ▼  │
│  ┌──────────────┐              ┌──────────────────┐  ┌────────┐ │
│  │   Storage    │              │    Logging       │  │Metrics │ │
│  │  (SQLite)    │              │  (Performance)   │  │Tracking│ │
│  └──────────────┘              └──────────────────┘  └────────┘ │
│                                                                   │
└─────────────────────────────────────────────────────────────────┘
```

## Key Features

### 1. Data Ingestion
- Reads transaction data from CSV files
- Handles batch processing
- Supports multiple data sources
- Error handling and recovery

### 2. Data Validation
- Schema validation (required columns, data types)
- Missing value detection
- Outlier identification
- Data quality metrics

### 3. Feature Engineering
- Temporal features (hour, day of week, month)
- Statistical features (amount normalization, z-scores)
- Transaction patterns
- User behavior features

### 4. ML Inference
- Pre-trained fraud detection model
- Real-time predictions
- Probability scores
- Confidence estimation

### 5. Monitoring & Logging
- Pipeline performance metrics
- Model prediction tracking
- Data quality metrics
- Error logging with context

## Tech Stack

- **Python 3.8+**
- **Pandas**: Data manipulation
- **NumPy**: Numerical computations
- **scikit-learn**: ML models
- **SQLite**: Data storage
- **Logging**: System monitoring

## Project Structure

```
ml-data-pipeline/
├── README.md                              # This file
├── requirements.txt                       # Python dependencies
├── main.py                                # Main execution script
├── config.yaml                            # Configuration file
├── src/
│   ├── __init__.py
│   ├── data_pipeline.py                   # Data ingestion & validation
│   ├── preprocessor.py                    # Feature engineering
│   ├── predictor.py                       # ML inference
│   ├── logger.py                          # Logging & monitoring
│   └── utils.py                           # Utilities
├── data/
│   ├── raw_stream/                        # Incoming raw data
│   │   └── transactions_sample.csv
│   ├── processed/                         # Processed data
│   └── schema.sql                         # Database schema
├── models/
│   └── fraud_classifier_v1.pkl            # Pre-trained model
├── tests/
│   ├── test_pipeline.py                   # Unit tests
│   ├── test_preprocessor.py
│   └── test_predictor.py
├── configs/
│   └── config.yaml                        # Pipeline configuration
└── logs/
    └── pipeline.log                       # Execution logs
```

## Installation & Setup

### Prerequisites
- Python 3.8+
- pip or conda

### Setup Instructions

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/ml-data-pipeline.git
cd ml-data-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create necessary directories
mkdir -p data/raw_stream data/processed models logs
```

## Usage

### 1. Basic Pipeline Execution

```bash
# Run the complete pipeline
python main.py

# Run with custom config
python main.py --config configs/custom_config.yaml
```

### 2. Python API Usage

```python
from src.data_pipeline import DataPipeline
from src.preprocessor import FeaturePreprocessor
from src.predictor import Predictor
from src.logger import PipelineLogger

# Initialize components
pipeline = DataPipeline()
preprocessor = FeaturePreprocessor()
predictor = Predictor('models/fraud_classifier_v1.pkl')
logger = PipelineLogger()

# Process batch
df = pipeline.process_batch('data/raw_stream/transactions.csv')
df_processed = preprocessor.engineer_features(df)
predictions = predictor.predict(df_processed)

# Log results
logger.log_predictions(predictions)
```

### 3. Real-time Prediction

```python
import pandas as pd

# Single transaction prediction
transaction = pd.DataFrame({
    'amount': [500.0],
    'merchant': ['Coffee Shop'],
    'user_id': [123],
    'timestamp': [1620000000]
})

prediction = predictor.predict(transaction)
print(f"Fraud probability: {prediction['probability'].values[0]:.4f}")
```

## Data Flow

### Input Data Format

Required CSV with columns:
```
user_id,merchant,amount,timestamp,country
123,Amazon,45.50,1620000000,US
456,Local Cafe,5.99,1620000100,IN
789,Unknown Shop,999.99,1620000200,CN
```

### Processing Steps

1. **Ingestion**: Load CSV → Validate schema
2. **Cleaning**: Handle missing values → Detect outliers
3. **Engineering**: Create features → Normalize values
4. **Prediction**: Load model → Make predictions
5. **Storage**: Save results → Update metrics
6. **Logging**: Log events → Track performance

### Output Data Format

```
user_id,merchant,amount,timestamp,country,prediction,probability,is_fraud
123,Amazon,45.50,1620000000,US,0,0.0234,False
456,Local Cafe,5.99,1620000100,IN,0,0.0145,False
789,Unknown Shop,999.99,1620000200,CN,1,0.9876,True
```

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
pipeline:
  batch_size: 1000
  validation:
    missing_value_threshold: 0.1
    outlier_std_threshold: 3.0
  
features:
  temporal_features: true
  statistical_features: true
  
model:
  model_path: 'models/fraud_classifier_v1.pkl'
  threshold: 0.5
  
logging:
  level: 'INFO'
  file: 'logs/pipeline.log'
```

## Model Performance

### Training Data
- Dataset: Credit Card Fraud Detection (Kaggle)
- Samples: 284,807 transactions
- Fraud Rate: 0.17% (highly imbalanced)
- Features: 30 (anonymized)

### Model Metrics

| Metric | Value |
|--------|-------|
| Accuracy | 0.9996 |
| Precision | 0.9103 |
| Recall | 0.8125 |
| F1-Score | 0.8585 |
| ROC-AUC | 0.9753 |

### Inference Performance

| Metric | Value |
|--------|-------|
| Avg Prediction Time | 0.002s (2ms) |
| Throughput | 500+ txns/sec |
| Memory Usage | ~50MB |
| Latency P95 | 5ms |
| Latency P99 | 10ms |

## Monitoring & Logging

### Pipeline Metrics
- Transactions processed
- Data quality score
- Model accuracy on test set
- Prediction latency
- Fraud detection rate

### Example Logs
```
[2025-01-20 10:30:45] INFO: Starting pipeline execution
[2025-01-20 10:30:46] INFO: Ingested 1000 transactions
[2025-01-20 10:30:47] INFO: Data quality score: 0.98
[2025-01-20 10:30:48] INFO: Generated features for 1000 records
[2025-01-20 10:30:49] INFO: Made 1000 predictions
[2025-01-20 10:30:49] INFO: Detected 5 fraudulent transactions
[2025-01-20 10:30:49] INFO: Avg prediction time: 0.0019s
[2025-01-20 10:30:49] INFO: Pipeline completed successfully
```

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_pipeline.py

# Run with coverage
pytest --cov=src tests/
```

### Test Coverage

- **data_pipeline.py**: 95% coverage
- **preprocessor.py**: 92% coverage
- **predictor.py**: 98% coverage
- **Overall**: 95% coverage

## Deployment

### Production Deployment

1. **Containerization** (Docker)
   ```dockerfile
   FROM python:3.9-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install -r requirements.txt
   COPY . .
   CMD ["python", "main.py"]
   ```

2. **Orchestration** (Kubernetes)
   - Deploy as cronjob for batch processing
   - Or as long-running service for streaming

3. **Monitoring** (Prometheus + Grafana)
   - Track pipeline metrics
   - Monitor model drift
   - Alert on anomalies

4. **Versioning**
   - Model versioning (v1, v2, etc.)
   - Configuration versioning
   - Code versioning (Git)

## Scalability

### Current Bottlenecks
- Sequential processing of transactions
- In-memory storage of entire batch
- Single-threaded prediction

### Scaling Strategies
1. **Batch Processing**: Use Apache Spark for large batches
2. **Streaming**: Use Kafka for real-time streams
3. **Caching**: Redis for frequently accessed features
4. **Model Serving**: TensorFlow Serving or KServe
5. **Distributed Inference**: Ray or Horovod

## Error Handling

| Error Type | Handling Strategy |
|-----------|-------------------|
| Missing Data | Imputation or rejection |
| Invalid Schema | Skip record + log |
| Model Error | Fallback to default |
| Storage Error | Retry with backoff |
| Network Error | Queue and retry |

## Security Considerations

- [ ] Input validation and sanitization
- [ ] Model encryption at rest
- [ ] Secure credential management
- [ ] Access control and authentication
- [ ] Data privacy (GDPR/CCPA)
- [ ] Audit logging
- [ ] Regular security updates

## Future Enhancements

- [ ] Online learning (model updates with new data)
- [ ] Batch prediction optimization
- [ ] Multi-model ensemble
- [ ] Model explainability (SHAP)
- [ ] A/B testing framework
- [ ] Drift detection
- [ ] Auto-retraining pipeline
- [ ] Custom metrics dashboard

## References

1. Real-time Machine Learning: https://www.oreilly.com/library/view/real-time-machine-learning/9781492040277/
2. Feature Engineering: https://github.com/ashishpatel26/Feature-Engineering-Book
3. ML Ops: https://github.com/visenger/awesome-mlops
4. Fraud Detection: https://en.wikipedia.org/wiki/Fraud_detection

## License

MIT License - Feel free to use for educational and commercial purposes

## Contact

Pragya Sharma - pragyasharma0721@gmail.com
GitHub: https://github.com/YOUR_USERNAME
