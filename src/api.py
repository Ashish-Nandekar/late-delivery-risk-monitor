"""
FastAPI application for Late Delivery Risk Predictor.

Provides endpoints for predictions, feedback, and health checks.
"""
import uuid
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import joblib
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, field_validator

from src.config import (
    FORBIDDEN_COLUMNS, MODEL_VERSION
)
from src.database import (
    init_database, save_prediction, save_feedback,
    increment_rejection, DB_PATH
)
from src.monitoring import get_monitoring_summary


# Global state
app = FastAPI(
    title="Late Delivery Risk Predictor",
    description="Estimates delivery risk at order placement time",
    version="1.0.0"
)

model_pipeline = None
model_metadata = None


def load_model():
    """Load the trained model and its metadata."""
    global model_pipeline, model_metadata
    
    # Import here to get the current config values
    from src.config import MODEL_PATH, MODEL_METADATA_PATH
    
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Train the model first with 'python -m src.train'"
        )
    
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {MODEL_METADATA_PATH}. "
            "Train the model first with 'python -m src.train'"
        )
    
    model_pipeline = joblib.load(MODEL_PATH)
    
    with open(MODEL_METADATA_PATH, "r") as f:
        model_metadata = json.load(f)
    
    print(f"✓ Loaded model: {model_metadata['model_version']}")
    print(f"  Created: {model_metadata['created_at']}")
    print(f"  Features: {', '.join(model_metadata['features']['all'])}")


@app.on_event("startup")
async def startup_event():
    """Initialize database and load model on startup."""
    try:
        init_database()
        load_model()
    except FileNotFoundError as e:
        print(f"⚠ Startup warning: {e}")
        print("  API will start but /predict will fail until model is trained")


# Pydantic models for request/response validation
class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "example": {
                "distance_km": 350.5,
                "estimated_delivery_days": 7,
                "items_count": 2,
                "freight_value": 25.80,
                "product_category": "electronics",
                "customer_state": "SP",
                "order_weekday": 1
            }
        }
    }
    
    distance_km: float = Field(..., ge=0, le=10000, description="Distance in kilometers (0-10000)")
    estimated_delivery_days: float = Field(..., ge=0, le=365, description="Estimated delivery time in days (0-365)")
    items_count: int = Field(..., ge=1, le=100, description="Number of items in order (1-100)")
    freight_value: float = Field(..., ge=0, le=10000, description="Freight cost in currency units (0-10000)")
    product_category: str = Field(..., min_length=1, description="Product category name")
    customer_state: str = Field(..., min_length=2, max_length=2, description="Two-letter state code")
    order_weekday: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    
    @field_validator("distance_km", "estimated_delivery_days", "freight_value")
    @classmethod
    def check_positive(cls, v, info):
        """Validate that numeric fields are non-negative."""
        if v < 0:
            raise ValueError(f"{info.field_name} must be non-negative")
        return v


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    prediction_id: str
    prediction: str  # "late_risk" or "low_risk"
    probability: float
    model_version: str
    timestamp: str


class FeedbackRequest(BaseModel):
    """Request model for feedback endpoint."""
    model_config = {
        "extra": "forbid",
        "json_schema_extra": {
            "example": {
                "late_delivery": True
            }
        }
    }
    
    late_delivery: bool = Field(..., description="True if delivered late, False if on-time")


class FeedbackResponse(BaseModel):
    """Response model for feedback endpoint."""
    message: str
    prediction_id: str
    timestamp: str


class HealthResponse(BaseModel):
    """Response model for health endpoint."""
    status: str
    model_version: Optional[str]
    model_loaded: bool
    database_accessible: bool
    details: Optional[str] = None


def validate_request_fields(request_dict: Dict[str, Any]) -> Optional[str]:
    """
    Validate that request contains only expected fields and no forbidden ones.
    
    Returns:
        None if valid, error message otherwise
    """
    expected_fields = {
        "distance_km", "estimated_delivery_days", "items_count", "freight_value",
        "product_category", "customer_state", "order_weekday"
    }
    
    received_fields = set(request_dict.keys())
    
    # Check for unexpected fields
    unexpected = received_fields - expected_fields
    if unexpected:
        return f"Unexpected fields: {', '.join(unexpected)}"
    
    # Check for forbidden post-delivery fields
    forbidden_found = [field for field in FORBIDDEN_COLUMNS if field in received_fields]
    if forbidden_found:
        return f"Forbidden post-delivery fields detected: {', '.join(forbidden_found)}"
    
    return None


def validate_categories(request: PredictionRequest) -> Optional[str]:
    """
    Validate that categorical values are in the allowed set from training.
    
    Returns:
        None if valid, error message otherwise
    """
    if model_metadata is None:
        return None
    
    allowed_categories = model_metadata.get("allowed_categories", {})
    
    # Check product_category
    if "product_category" in allowed_categories:
        if request.product_category not in allowed_categories["product_category"]:
            return f"Invalid product_category: '{request.product_category}' not in training data"
    
    # Check customer_state
    if "customer_state" in allowed_categories:
        if request.customer_state not in allowed_categories["customer_state"]:
            return f"Invalid customer_state: '{request.customer_state}' not in training data"
    
    return None


@app.get("/health", response_model=HealthResponse)
async def health():
    """
    Health check endpoint.
    
    Returns model status and database accessibility.
    """
    model_loaded = model_pipeline is not None and model_metadata is not None
    
    # Check database
    db_accessible = False
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        init_database()
        db_accessible = True
    except Exception as e:
        db_accessible = False
    
    # Determine overall status
    if model_loaded and db_accessible:
        status_str = "healthy"
        details = None
    elif not model_loaded:
        status_str = "degraded"
        details = f"Model not loaded. Train the model with 'python -m src.train' and restart the API."
    elif not db_accessible:
        status_str = "degraded"
        details = "Database not accessible"
    else:
        status_str = "unhealthy"
        details = "Model not loaded and database not accessible"
    
    return HealthResponse(
        status=status_str,
        model_version=model_metadata["model_version"] if model_metadata else None,
        model_loaded=model_loaded,
        database_accessible=db_accessible,
        details=details
    )


@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
async def predict(request: PredictionRequest):
    """
    Make a prediction for an order.
    
    Validates input, makes prediction, saves to database, and returns result.
    """
    # Check if model is loaded
    if model_pipeline is None or model_metadata is None:
        from src.config import DB_PATH
        increment_rejection("missing_field", DB_PATH)  # Log as system error
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train the model first with 'python -m src.train'"
        )
    
    # Validate no unexpected fields (Pydantic already validates required fields and types)
    request_dict = request.model_dump()
    field_error = validate_request_fields(request_dict)
    if field_error:
        from src.config import DB_PATH
        increment_rejection("unexpected_field", DB_PATH)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=field_error
        )
    
    # Validate categories
    category_error = validate_categories(request)
    if category_error:
        from src.config import DB_PATH
        increment_rejection("invalid_category", DB_PATH)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=category_error
        )
    
    # Prepare features in the correct order
    feature_order = model_metadata["features"]["all"]
    features_dict = {
        "distance_km": request.distance_km,
        "estimated_delivery_days": request.estimated_delivery_days,
        "items_count": request.items_count,
        "freight_value": request.freight_value,
        "order_weekday": request.order_weekday,
        "product_category": request.product_category,
        "customer_state": request.customer_state
    }
    
    # Create feature array in correct order
    import pandas as pd
    X = pd.DataFrame([features_dict])[feature_order]
    
    # Make prediction
    try:
        y_pred = model_pipeline.predict(X)[0]
        y_proba = model_pipeline.predict_proba(X)[0, 1]  # Probability of late delivery
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )
    
    # Map prediction to label
    prediction_label = "late_risk" if y_pred == 1 else "low_risk"
    
    # Generate prediction ID and timestamp
    prediction_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    
    # Save to database
    try:
        from src.config import DB_PATH
        save_prediction(
            prediction_id=prediction_id,
            timestamp=timestamp,
            model_version=model_metadata["model_version"],
            prediction=prediction_label,
            probability=float(y_proba),
            features=features_dict,
            db_path=DB_PATH
        )
    except Exception as e:
        # Log but don't fail the request
        print(f"Warning: Failed to save prediction to database: {e}")
    
    return PredictionResponse(
        prediction_id=prediction_id,
        prediction=prediction_label,
        probability=float(y_proba),
        model_version=model_metadata["model_version"],
        timestamp=timestamp
    )


@app.post("/feedback/{prediction_id}", response_model=FeedbackResponse, status_code=status.HTTP_200_OK)
async def submit_feedback(prediction_id: str, feedback: FeedbackRequest):
    """
    Submit feedback for a prediction.
    
    Args:
        prediction_id: UUID of the prediction
        feedback: Ground truth outcome
    
    Returns 404 if prediction_id not found, 409 if feedback already exists.
    """
    from src.config import DB_PATH
    error = save_feedback(prediction_id, feedback.late_delivery, DB_PATH)
    
    if error:
        if "not found" in error:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=error
            )
        elif "already exists" in error:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=error
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=error
            )
    
    timestamp = datetime.now().isoformat()
    
    return FeedbackResponse(
        message="Feedback recorded successfully",
        prediction_id=prediction_id,
        timestamp=timestamp
    )


@app.get("/monitoring/summary")
async def monitoring_summary():
    """
    Get comprehensive monitoring summary.
    
    Returns:
        - Prediction statistics (total, by label, percentages)
        - Input quality issues (rejection counts by type)
        - Prediction shift detection (recent vs baseline late_risk rate)
        - Input drift detection (PSI for numeric, proportion changes for categorical)
        - Performance metrics (precision, recall, confusion matrix from feedback)
    """
    from src.config import DB_PATH
    
    try:
        summary = get_monitoring_summary(DB_PATH)
        return summary
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate monitoring summary: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    from src.config import API_HOST, API_PORT
    
    print("=" * 60)
    print("Late Delivery Risk Predictor API")
    print("=" * 60)
    
    uvicorn.run(app, host=API_HOST, port=API_PORT)
