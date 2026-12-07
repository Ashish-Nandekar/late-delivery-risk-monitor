"""
Tests for FastAPI application.

These tests use a temporary database and mock model for isolation.
"""
import pytest
import json
import tempfile
import joblib
from pathlib import Path
from datetime import datetime

from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from src.api import app, load_model
from src import config
from src.database import init_database, get_prediction_stats, get_rejection_counts
from src.monitoring import (
    calculate_psi, calculate_categorical_drift,
    detect_prediction_shift, calculate_performance_metrics
)


# Fixtures
@pytest.fixture
def temp_dirs(tmp_path):
    """Create temporary directories for testing."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    
    db_path = tmp_path / "test.db"
    
    # Override config paths
    config.MODELS_DIR = models_dir
    config.MODEL_PATH = models_dir / f"{config.MODEL_VERSION}.joblib"
    config.MODEL_METADATA_PATH = models_dir / f"{config.MODEL_VERSION}.json"
    config.DB_PATH = db_path
    
    yield {
        "models_dir": models_dir,
        "db_path": db_path
    }
    
    # Cleanup
    config.MODELS_DIR = Path(__file__).parent.parent / "models"
    config.MODEL_PATH = config.MODELS_DIR / f"{config.MODEL_VERSION}.joblib"
    config.MODEL_METADATA_PATH = config.MODELS_DIR / f"{config.MODEL_VERSION}.json"
    config.DB_PATH = Path(__file__).parent.parent / "predictions.db"


@pytest.fixture
def mock_model(temp_dirs):
    """Create a minimal mock model for testing."""
    # Create a simple pipeline
    numeric_features = ["distance_km", "estimated_delivery_days", "items_count", "freight_value", "order_weekday"]
    categorical_features = ["product_category", "customer_state"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )
    
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42))
    ])
    
    # Create minimal training data
    import pandas as pd
    import numpy as np
    
    X_train = pd.DataFrame({
        "distance_km": [100.0, 200.0, 300.0, 400.0],
        "estimated_delivery_days": [5.0, 7.0, 10.0, 12.0],
        "items_count": [1, 2, 1, 3],
        "freight_value": [10.0, 20.0, 15.0, 25.0],
        "order_weekday": [0, 1, 2, 3],
        "product_category": ["electronics", "books", "electronics", "books"],
        "customer_state": ["SP", "RJ", "SP", "MG"]
    })
    
    y_train = [0, 1, 0, 1]
    
    pipeline.fit(X_train, y_train)
    
    # Save pipeline
    joblib.dump(pipeline, config.MODEL_PATH)
    
    # Create metadata
    metadata = {
        "model_version": config.MODEL_VERSION,
        "created_at": datetime.now().isoformat(),
        "features": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "all": numeric_features + categorical_features
        },
        "allowed_categories": {
            "product_category": ["electronics", "books", "clothing"],
            "customer_state": ["SP", "RJ", "MG", "RS"]
        },
        "baseline_statistics": {
            "numeric_stats": {
                "distance_km": {"mean": 250.0, "std": 100.0},
                "estimated_delivery_days": {"mean": 8.5, "std": 3.0}
            },
            "categorical_stats": {
                "product_category": {"electronics": 0.5, "books": 0.5},
                "customer_state": {"SP": 0.5, "RJ": 0.25, "MG": 0.25}
            },
            "baseline_late_rate": 0.5
        }
    }
    
    with open(config.MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f)
    
    # Initialize database
    init_database(config.DB_PATH)
    
    # Load model into the app
    load_model()
    
    return pipeline


@pytest.fixture
def client(mock_model):
    """Create a test client with mocked model."""
    return TestClient(app)


# Test 1: Valid prediction
def test_valid_prediction(client):
    """Test that a valid prediction is returned and persisted."""
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 200
    
    data = response.json()
    assert "prediction_id" in data
    assert data["prediction"] in ["late_risk", "low_risk"]
    assert 0 <= data["probability"] <= 1
    assert data["model_version"] == config.MODEL_VERSION
    assert "timestamp" in data
    
    # Check database
    stats = get_prediction_stats(config.DB_PATH)
    assert stats["total_predictions"] == 1


# Test 2: Missing required field
def test_missing_field(client):
    """Test that missing required fields are rejected."""
    request_data = {
        "distance_km": 350.5,
        # Missing estimated_delivery_days
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 422  # Unprocessable Entity


# Test 3: Wrong type
def test_wrong_type(client):
    """Test that wrong types are rejected."""
    request_data = {
        "distance_km": "not_a_number",  # Should be float
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 422


# Test 4: Invalid category
def test_invalid_category(client):
    """Test that invalid categories are rejected."""
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "unknown_category",  # Not in allowed categories
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 422
    assert "Invalid product_category" in response.json()["detail"]
    
    # Check rejection count
    counts = get_rejection_counts(config.DB_PATH)
    assert counts["invalid_category"] > 0


# Test 5: Out of range value
def test_out_of_range(client):
    """Test that out-of-range values are rejected."""
    request_data = {
        "distance_km": -100,  # Negative distance
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 422


# Test 6: Unexpected field (including forbidden post-delivery field)
def test_unexpected_field(client):
    """Test that unexpected fields are rejected."""
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1,
        "review_score": 5  # Forbidden post-delivery field
    }
    
    response = client.post("/predict", json=request_data)
    
    assert response.status_code == 422
    detail = response.json()["detail"]
    detail_str = str(detail).lower() if not isinstance(detail, str) else detail.lower()
    assert "review_score" in detail_str or "extra" in detail_str


# Test 7: Valid feedback
def test_valid_feedback(client):
    """Test that valid feedback updates metrics."""
    # First make a prediction
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    pred_response = client.post("/predict", json=request_data)
    prediction_id = pred_response.json()["prediction_id"]
    
    # Submit feedback
    feedback_data = {"late_delivery": True}
    feedback_response = client.post(f"/feedback/{prediction_id}", json=feedback_data)
    
    assert feedback_response.status_code == 200
    assert feedback_response.json()["message"] == "Feedback recorded successfully"
    assert feedback_response.json()["prediction_id"] == prediction_id
    
    # Check database
    stats = get_prediction_stats(config.DB_PATH)
    assert stats["feedback_count"] == 1


# Test 8: Feedback for unknown prediction ID
def test_feedback_unknown_id(client):
    """Test that feedback for unknown prediction ID returns 404."""
    feedback_data = {"late_delivery": True}
    response = client.post("/feedback/unknown-id-12345", json=feedback_data)
    
    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()


# Test 9: Duplicate feedback
def test_duplicate_feedback(client):
    """Test that duplicate feedback is rejected with 409."""
    # Make a prediction
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    
    pred_response = client.post("/predict", json=request_data)
    prediction_id = pred_response.json()["prediction_id"]
    
    # Submit feedback first time
    feedback_data = {"late_delivery": True}
    client.post(f"/feedback/{prediction_id}", json=feedback_data)
    
    # Try to submit again
    feedback_data2 = {"late_delivery": False}
    response = client.post(f"/feedback/{prediction_id}", json=feedback_data2)
    
    assert response.status_code == 409
    assert "already exists" in response.json()["detail"].lower()


# Test 10: Health endpoint
def test_health_endpoint(client):
    """Test health endpoint returns model status."""
    response = client.get("/health")
    
    assert response.status_code == 200
    
    data = response.json()
    assert "status" in data
    assert "model_version" in data
    assert data["model_loaded"] is True
    assert data["database_accessible"] is True


# Test 11: Health endpoint when model is missing
def test_health_endpoint_no_model(temp_dirs):
    """Test health endpoint behavior when model is missing."""
    # Don't create mock model, just initialize database
    init_database(config.DB_PATH)
    
    # Reset global state
    from src import api
    api.model_pipeline = None
    api.model_metadata = None
    
    client = TestClient(app)
    response = client.get("/health")
    
    assert response.status_code == 200
    data = response.json()
    assert data["model_loaded"] is False
    assert "details" in data


# Test 12: Monitoring endpoint returns summary
def test_monitoring_endpoint(client, mock_model):
    """Test that monitoring endpoint returns comprehensive summary."""
    # Make some predictions first
    for i in range(5):
        request_data = {
            "distance_km": 300.0 + i * 10,
            "estimated_delivery_days": 7,
            "items_count": 2,
            "freight_value": 25.80,
            "product_category": "electronics",
            "customer_state": "SP",
            "order_weekday": i % 7
        }
        client.post("/predict", json=request_data)
    
    # Get monitoring summary
    response = client.get("/monitoring/summary")
    
    assert response.status_code == 200
    data = response.json()
    
    # Check structure
    assert "prediction_stats" in data
    assert "input_quality" in data
    assert "prediction_shift" in data
    assert "input_drift" in data
    assert "performance_metrics" in data
    
    # Check prediction stats
    assert data["prediction_stats"]["total_predictions"] == 5
    
    # Check prediction shift has required fields
    assert "status" in data["prediction_shift"]
    assert "explanation" in data["prediction_shift"]


# Test 13: Insufficient feedback handling
def test_insufficient_feedback_metrics(client, mock_model):
    """Test that insufficient feedback shows appropriate message."""
    # Make a prediction (no feedback)
    request_data = {
        "distance_km": 350.5,
        "estimated_delivery_days": 7,
        "items_count": 2,
        "freight_value": 25.80,
        "product_category": "electronics",
        "customer_state": "SP",
        "order_weekday": 1
    }
    client.post("/predict", json=request_data)
    
    # Get monitoring
    response = client.get("/monitoring/summary")
    
    assert response.status_code == 200
    data = response.json()
    
    perf = data["performance_metrics"]
    assert perf["feedback_count"] < config.MIN_FEEDBACK_FOR_METRICS
    assert perf["precision"] is None
    assert perf["recall"] is None
    assert "Insufficient feedback" in perf["message"]


# Test 14: Performance metrics with sufficient feedback
def test_performance_metrics_with_feedback(client, mock_model):
    """Test that performance metrics are calculated with sufficient feedback."""
    # Make predictions and add feedback
    for i in range(15):
        request_data = {
            "distance_km": 350.5,
            "estimated_delivery_days": 7,
            "items_count": 2,
            "freight_value": 25.80,
            "product_category": "electronics",
            "customer_state": "SP",
            "order_weekday": 1
        }
        pred_response = client.post("/predict", json=request_data)
        prediction_id = pred_response.json()["prediction_id"]
        
        # Alternate feedback
        feedback_data = {"late_delivery": i % 2 == 0}
        client.post(f"/feedback/{prediction_id}", json=feedback_data)
    
    # Get monitoring
    response = client.get("/monitoring/summary")
    
    assert response.status_code == 200
    data = response.json()
    
    perf = data["performance_metrics"]
    assert perf["feedback_count"] == 15
    assert perf["precision"] is not None
    assert perf["recall"] is not None
    assert perf["confusion_matrix"] is not None
    assert perf["message"] is None


# Test 15: Prediction shift detection
def test_prediction_shift_detection(client, mock_model):
    """Test that shifted predictions are detected."""
    from src.database import save_prediction
    from datetime import datetime
    import uuid
    
    # Manually insert predictions with high late_risk rate
    for i in range(50):
        save_prediction(
            prediction_id=str(uuid.uuid4()),
            timestamp=datetime.now().isoformat(),
            model_version=config.MODEL_VERSION,
            prediction="late_risk",  # All late_risk
            probability=0.8,
            features={
                "distance_km": 400.0,
                "estimated_delivery_days": 5.0,
                "items_count": 2,
                "freight_value": 30.0,
                "product_category": "electronics",
                "customer_state": "SP",
                "order_weekday": 1
            },
            db_path=config.DB_PATH
        )
    
    # Check shift detection
    shift = detect_prediction_shift(config.DB_PATH)
    
    # Should detect shift (100% late_risk vs ~50% baseline)
    assert shift["recent_late_rate"] > 0.9
    assert shift["status"] == "shift_detected"
    assert "exceeds" in shift["explanation"].lower()


# Test 16: Input drift detection (PSI)
def test_psi_calculation():
    """Test PSI calculation for numeric features."""
    # No drift case - values from same distribution
    baseline_mean = 100.0
    baseline_std = 20.0
    # Generate values from exact baseline distribution
    import numpy as np
    np.random.seed(42)
    current_values = list(np.random.normal(baseline_mean, baseline_std, 200))
    
    psi = calculate_psi(baseline_mean, baseline_std, current_values)
    # PSI from same distribution should be low but may have some sampling variation
    assert psi < 1.0, f"PSI for same distribution should be <1.0, got {psi:.4f}"
    
    # Drift case - significantly shifted mean
    shifted_values = list(np.random.normal(baseline_mean + 60, baseline_std, 200))
    psi_shifted = calculate_psi(baseline_mean, baseline_std, shifted_values)
    # Significantly shifted should have higher PSI
    assert psi_shifted > psi, "Shifted distribution should have higher PSI"
    assert psi_shifted > 1.0, f"Shifted distribution PSI should be >1.0, got {psi_shifted:.4f}"


# Test 17: Categorical drift detection
def test_categorical_drift_detection():
    """Test categorical drift detection."""
    baseline_proportions = {"A": 0.5, "B": 0.3, "C": 0.2}
    
    # No drift case
    normal_values = ["A"] * 50 + ["B"] * 30 + ["C"] * 20
    max_drift, status = calculate_categorical_drift(baseline_proportions, normal_values)
    assert status == "stable"
    assert max_drift < 0.15
    
    # Drift case - category A becomes dominant
    shifted_values = ["A"] * 80 + ["B"] * 10 + ["C"] * 10
    max_drift_shifted, status_shifted = calculate_categorical_drift(baseline_proportions, shifted_values)
    assert status_shifted == "drift_detected"
    assert max_drift_shifted > 0.15


# Test 18: One-class feedback handling
def test_one_class_feedback(client):
    """Test that one-class feedback shows appropriate message."""
    # Make predictions with only one class of feedback
    for i in range(12):
        request_data = {
            "distance_km": 350.5,
            "estimated_delivery_days": 7,
            "items_count": 2,
            "freight_value": 25.80,
            "product_category": "electronics",
            "customer_state": "SP",
            "order_weekday": 1
        }
        pred_response = client.post("/predict", json=request_data)
        prediction_id = pred_response.json()["prediction_id"]
        
        # All same feedback
        feedback_data = {"late_delivery": True}
        client.post(f"/feedback/{prediction_id}", json=feedback_data)
    
    # Check metrics
    perf = calculate_performance_metrics(config.DB_PATH)
    assert perf["feedback_count"] >= config.MIN_FEEDBACK_FOR_METRICS
    assert perf["message"] is not None
    assert "one class" in perf["message"].lower()


def test_batch_scores_valid_rows_and_counts_rejected_rows(client):
    valid = {
        "distance_km": "350.5", "estimated_delivery_days": "7", "items_count": "2",
        "freight_value": "25.80", "product_category": "electronics",
        "customer_state": "SP", "order_weekday": "1",
    }
    response = client.post("/predict/batch", json={"orders": [
        valid,
        {**valid, "review_score": "5"},
        {**valid, "estimated_delivery_days": "-1"},
    ]})
    assert response.status_code == 200
    first, second, third = response.json()
    assert first["row"] == 1 and first["result"]["prediction_id"]
    assert second["row"] == 2 and "review_score" in second["error"]
    assert third["row"] == 3 and "estimated_delivery_days" in third["error"]
    assert get_prediction_stats(config.DB_PATH)["total_predictions"] == 1
    assert get_rejection_counts(config.DB_PATH)["unexpected_field"] == 1
    assert get_rejection_counts(config.DB_PATH)["out_of_range"] == 1


def test_single_prediction_rejection_is_counted(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422
    assert get_rejection_counts(config.DB_PATH)["missing_field"] == 1


def test_empirical_psi_includes_values_outside_training_range():
    training = [0, 0, 2, 2]
    assert calculate_psi(1, 1, training, [1], [0.5, 0.5]) == pytest.approx(0)
    assert calculate_psi(1, 1, [100] * 4, [1], [0.5, 0.5]) > 0.1

