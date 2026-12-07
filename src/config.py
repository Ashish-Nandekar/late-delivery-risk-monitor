"""
Configuration for the Late Delivery Risk Predictor.

All paths and thresholds are centralized here and can be overridden
via environment variables for testing.
"""
import os
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", PROJECT_ROOT / "reports"))
DB_PATH = Path(os.getenv("DB_PATH", PROJECT_ROOT / "predictions.db"))

# Model configuration
MODEL_VERSION = "risk-v2"
MODEL_PATH = MODELS_DIR / f"{MODEL_VERSION}.joblib"
MODEL_METADATA_PATH = MODELS_DIR / f"{MODEL_VERSION}.json"

# Training configuration
TRAIN_TEST_SPLIT_DATE = "2018-07-01"
VALIDATION_START_DATE = "2018-04-01"
RANDOM_STATE = 42

NUMERIC_FEATURES = (
    "distance_km", "estimated_delivery_days", "items_count", "freight_value", "order_weekday"
)
CATEGORICAL_FEATURES = ("product_category", "customer_state")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
MAX_BATCH_SIZE = 100

# Monitoring configuration
PSI_THRESHOLD = 0.1  # PSI > 0.1 flags drift for numeric features
CATEGORICAL_DRIFT_THRESHOLD = 0.15  # 15% proportion change flags drift
PREDICTION_SHIFT_THRESHOLD = 0.05  # 5 percentage point difference flags shift
PREDICTION_SHIFT_WINDOW = 100  # Most recent N predictions for shift detection
MIN_FEEDBACK_FOR_METRICS = 10  # Minimum feedback count to compute precision/recall

# API configuration
API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Feature configuration - will be populated from model metadata at runtime
ALLOWED_FEATURES = []
ALLOWED_CATEGORIES = {}

# Forbidden columns that indicate leakage (post-delivery information)
FORBIDDEN_COLUMNS = [
    "order_delivered_customer_date",
    "order_delivered_carrier_date",
    "review_score",
    "review_comment_message",
    "review_creation_date",
    "review_answer_timestamp",
    "shipping_limit_date"  # Carrier deadline, not known at purchase
]
