"""
Tests for data preparation module.
"""
import pytest
import pandas as pd
import numpy as np
from src.data_prep import (
    haversine_distance, 
    check_for_leakage,
    get_class_balance
)
from src.config import FORBIDDEN_COLUMNS


def test_haversine_distance():
    """Test distance calculation between two known points."""
    # Distance from São Paulo to Rio de Janeiro (approx 360 km)
    sp_lat, sp_lon = -23.5505, -46.6333
    rj_lat, rj_lon = -22.9068, -43.1729
    
    distance = haversine_distance(sp_lat, sp_lon, rj_lat, rj_lon)
    
    # Should be approximately 360 km (allowing 10% tolerance)
    assert 320 < distance < 400, f"Expected ~360 km, got {distance:.1f} km"


def test_haversine_distance_same_point():
    """Test that distance from a point to itself is zero."""
    distance = haversine_distance(0, 0, 0, 0)
    assert distance < 0.1, f"Expected ~0 km, got {distance:.1f} km"


def test_leakage_check_passes_with_valid_features():
    """Leakage check should pass when no forbidden columns are present."""
    # Create a sample DataFrame with only valid features
    df = pd.DataFrame({
        "order_id": ["A", "B"],
        "order_purchase_timestamp": pd.to_datetime(["2018-01-01", "2018-01-02"]),
        "late_delivery": [0, 1],
        "distance_km": [100.0, 200.0],
        "estimated_delivery_days": [5, 7],
        "items_count": [1, 2],
        "product_category": ["books", "electronics"],
        "customer_state": ["SP", "RJ"]
    })
    
    feature_names = ["distance_km", "estimated_delivery_days", "items_count", 
                     "product_category", "customer_state"]
    
    # Should not raise
    check_for_leakage(df, feature_names)


def test_leakage_check_fails_with_forbidden_feature():
    """Leakage check should fail when forbidden columns appear in features."""
    df = pd.DataFrame({
        "order_id": ["A", "B"],
        "late_delivery": [0, 1],
        "distance_km": [100.0, 200.0],
        "review_score": [5, 3]  # Forbidden: post-delivery information
    })
    
    feature_names = ["distance_km", "review_score"]
    
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        check_for_leakage(df, feature_names)


def test_leakage_check_fails_with_forbidden_data_column():
    """Leakage check should fail when forbidden columns appear in DataFrame."""
    df = pd.DataFrame({
        "order_id": ["A", "B"],
        "late_delivery": [0, 1],
        "distance_km": [100.0, 200.0],
        "order_delivered_customer_date": pd.to_datetime(["2018-01-05", "2018-01-10"])
    })
    
    feature_names = ["distance_km"]
    
    with pytest.raises(ValueError, match="LEAKAGE DETECTED"):
        check_for_leakage(df, feature_names)


def test_get_class_balance():
    """Test class balance computation."""
    df = pd.DataFrame({
        "late_delivery": [0, 0, 0, 1, 1]  # 3 on-time, 2 late
    })
    
    n_low_risk, n_late, late_rate = get_class_balance(df)
    
    assert n_low_risk == 3
    assert n_late == 2
    assert abs(late_rate - 0.4) < 0.01


def test_forbidden_columns_list():
    """Verify that FORBIDDEN_COLUMNS contains expected post-delivery fields."""
    expected = [
        "order_delivered_customer_date",
        "order_delivered_carrier_date",
        "review_score",
        "review_comment_message",
        "review_creation_date",
        "review_answer_timestamp",
        "shipping_limit_date"
    ]
    
    for col in expected:
        assert col in FORBIDDEN_COLUMNS, f"{col} should be in FORBIDDEN_COLUMNS"
