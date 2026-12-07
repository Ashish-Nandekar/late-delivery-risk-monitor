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
