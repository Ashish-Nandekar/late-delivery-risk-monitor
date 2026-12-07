"""
Tests for model training and artifact handling.
"""
import pytest
import json
from pathlib import Path
from src.config import MODEL_PATH, MODEL_METADATA_PATH


def test_model_artifact_exists():
    """Test that model artifact file exists after training."""
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained yet. Run 'python -m src.train' first.")
    
    assert MODEL_PATH.exists(), f"Model file should exist at {MODEL_PATH}"
    assert MODEL_PATH.suffix == ".joblib", "Model should be saved as .joblib"


def test_model_metadata_exists():
    """Test that model metadata file exists after training."""
    if not MODEL_METADATA_PATH.exists():
        pytest.skip("Model not trained yet. Run 'python -m src.train' first.")
    
    assert MODEL_METADATA_PATH.exists(), f"Metadata file should exist at {MODEL_METADATA_PATH}"
    assert MODEL_METADATA_PATH.suffix == ".json", "Metadata should be saved as .json"


def test_model_metadata_structure():
    """Test that metadata contains required fields."""
    if not MODEL_METADATA_PATH.exists():
        pytest.skip("Model not trained yet. Run 'python -m src.train' first.")
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    
    # Required top-level fields
    required_fields = [
        "model_version",
        "created_at",
        "train_test_split_date",
        "validation_size",
        "decision_threshold",
        "features",
        "baseline_statistics",
        "metrics",
        "allowed_categories"
    ]
    
    for field in required_fields:
        assert field in metadata, f"Metadata should contain '{field}'"
    
    # Features structure
    assert "numeric" in metadata["features"]
    assert "categorical" in metadata["features"]
    assert "all" in metadata["features"]
    
    # Baseline statistics structure
    baseline = metadata["baseline_statistics"]
    assert "numeric_stats" in baseline
    assert "categorical_stats" in baseline
    assert "baseline_late_rate" in baseline
    
    # Metrics structure
    metrics = metadata["metrics"]
    assert "confusion_matrix" in metrics
    assert "roc_auc" in metrics
    assert "precision" in metrics
    assert "recall" in metrics


def test_no_leakage_in_model_features():
    """Verify that model features do not contain forbidden post-delivery columns."""
    if not MODEL_METADATA_PATH.exists():
        pytest.skip("Model not trained yet. Run 'python -m src.train' first.")
    
    from src.config import FORBIDDEN_COLUMNS
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    
    all_features = metadata["features"]["all"]
    
    # Check for any forbidden columns
    forbidden_in_features = [col for col in FORBIDDEN_COLUMNS if col in all_features]
    
    assert len(forbidden_in_features) == 0, (
        f"Model features contain forbidden post-delivery columns: {forbidden_in_features}"
    )


def test_model_has_reasonable_performance():
    """Check that risk ranking beats chance and saves operating metrics."""
    if not MODEL_METADATA_PATH.exists():
        pytest.skip("Model not trained yet. Run 'python -m src.train' first.")
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    
    metrics = metadata["metrics"]
    baseline_accuracy = metrics["baseline_accuracy"]
    roc_auc = metrics["roc_auc"]
    
    # ROC-AUC should be better than random (0.5)
    assert roc_auc > 0.5, f"ROC-AUC ({roc_auc:.3f}) should be better than random (0.5)"
    
    # ROC-AUC should be better than 0.6 for a meaningful model
    assert roc_auc > 0.6, (
        f"ROC-AUC ({roc_auc:.3f}) should be at least 0.6 to be useful. "
        f"If this fails, the model may not be learning useful patterns."
    )
    assert metrics["pr_auc"] > metrics["test_late_rate"], (
        "PR-AUC should exceed the late-delivery prevalence baseline"
    )
    assert metrics["precision"] > metrics["test_late_rate"], (
        "Selected-threshold precision should exceed the prevalence baseline"
    )
    assert 0 < metrics["decision_threshold"] < 1
    assert 0 <= metrics["brier_score"] <= 1
