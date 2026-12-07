"""
FastAPI application for Late Delivery Risk Predictor.

Provides endpoints for predictions, feedback, and health checks.
"""
import uuid
import json
import logging
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import datetime
from typing import Dict, Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from src import config
from src.database import (
    init_database, save_prediction, save_feedback,
    increment_rejection
)
from src.monitoring import get_monitoring_summary


model_pipeline = None
model_metadata = None
logger = logging.getLogger(__name__)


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
    
    pipeline = joblib.load(MODEL_PATH)
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    if tuple(metadata["features"]["all"]) != config.FEATURES:
        raise ValueError("Model metadata has an incompatible feature schema.")
    model_pipeline, model_metadata = pipeline, metadata
    
    print(f"[OK] Loaded model: {model_metadata['model_version']}")
    print(f"  Created: {model_metadata['created_at']}")
    print(f"  Features: {', '.join(model_metadata['features']['all'])}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database and load model on startup."""
    global model_pipeline, model_metadata
    model_pipeline = model_metadata = None
    init_database(config.DB_PATH)
    try:
        load_model()
    except FileNotFoundError as e:
        print(f"[WARN] Startup warning: {e}")
        print("  API will start but /predict will fail until model is trained")
    yield


app = FastAPI(
    title="Late Delivery Risk Predictor",
    description="Estimates delivery risk at order placement time",
    version="1.0.0",
    lifespan=lifespan,
)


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
                "product_category": "informatica_acessorios",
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


class BatchPredictionRequest(BaseModel):
    model_config = {"extra": "forbid"}
    orders: list[dict[str, Any]] = Field(min_length=1, max_length=config.MAX_BATCH_SIZE)


class BatchPredictionResult(BaseModel):
    row: int
    result: PredictionResponse | None = None
    error: str | None = None


def record_rejection(issue: str) -> None:
    try:
        increment_rejection(issue, config.DB_PATH)
    except sqlite3.Error:
        logger.exception("Could not record prediction rejection")


def prediction_validation_errors(errors: list[dict]) -> list[dict]:
    issue_types = {
        "missing": "missing_field", "extra_forbidden": "unexpected_field",
        "greater_than_equal": "out_of_range", "less_than_equal": "out_of_range",
        "string_too_short": "out_of_range", "string_too_long": "out_of_range",
        "finite_number": "out_of_range",
    }
    for issue in {issue_types.get(error["type"], "wrong_type") for error in errors}:
        record_rejection(issue)
    return [{key: error[key] for key in ("type", "loc", "msg")} for error in errors]


@app.exception_handler(RequestValidationError)
async def track_request_validation(request: Request, exc: RequestValidationError):
    errors = exc.errors()
    if request.url.path in {"/predict", "/predict/batch"}:
        detail = prediction_validation_errors(errors)
    else:
        detail = [{key: error[key] for key in ("type", "loc", "msg")} for error in errors]
    return JSONResponse(status_code=422, content={"detail": detail})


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
def health():
    """
    Health check endpoint.
    
    Returns model status and database accessibility.
    """
    model_loaded = model_pipeline is not None and model_metadata is not None
    
    # Check database
    db_accessible = False
    try:
        if config.DB_PATH.is_file():
            with closing(sqlite3.connect(config.DB_PATH)) as connection:
                connection.execute("SELECT 1 FROM predictions LIMIT 1")
                db_accessible = True
    except sqlite3.Error:
        db_accessible = False
    
    # Determine overall status
    if model_loaded and db_accessible:
        status_str = "healthy"
        details = None
    elif not model_loaded and not db_accessible:
        status_str = "unhealthy"
        details = "Model not loaded and database not accessible"
    elif not model_loaded:
        status_str = "degraded"
        details = f"Model not loaded. Train the model with 'python -m src.train' and restart the API."
    else:
        status_str = "degraded"
        details = "Database not accessible"
    
    return HealthResponse(
        status=status_str,
        model_version=model_metadata["model_version"] if model_metadata else None,
        model_loaded=model_loaded,
        database_accessible=db_accessible,
        details=details
    )


def require_model() -> None:
    if model_pipeline is None or model_metadata is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Train the model first with 'python -m src.train'"
        )


@app.get("/model")
def model_info():
    require_model()
    return {
        "model_version": model_metadata["model_version"],
        "threshold": model_metadata.get("decision_threshold", 0.5),
        "allowed_categories": model_metadata.get("allowed_categories", {}),
        "examples": model_metadata.get("examples", {}),
        "metrics": model_metadata.get("metrics", {}),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """Validate, score and persist a prediction for an order."""
    require_model()
    
    # Validate categories
    category_error = validate_categories(request)
    if category_error:
        record_rejection("invalid_category")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=category_error
        )
    
    # Prepare features in the correct order
    features_dict = request.model_dump()
    X = pd.DataFrame([features_dict], columns=config.FEATURES)
    
    # Make prediction
    try:
        y_proba = model_pipeline.predict_proba(X)[0, 1]  # Probability of late delivery
        threshold = float(model_metadata.get("decision_threshold", 0.5))
        y_pred = int(y_proba >= threshold)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed."
        )
    
    # Map prediction to label
    prediction_label = "late_risk" if y_pred == 1 else "low_risk"
    
    # Generate prediction ID and timestamp
    prediction_id = str(uuid.uuid4())
    timestamp = datetime.now().isoformat()
    
    # Save to database
    try:
        save_prediction(
            prediction_id=prediction_id,
            timestamp=timestamp,
            model_version=model_metadata["model_version"],
            prediction=prediction_label,
            probability=float(y_proba),
            features=features_dict,
            db_path=config.DB_PATH
        )
    except sqlite3.Error:
        logger.exception("Could not save prediction")
        raise HTTPException(status_code=503, detail="Prediction could not be saved. Retry later.")
    
    return PredictionResponse(
        prediction_id=prediction_id,
        prediction=prediction_label,
        probability=float(y_proba),
        model_version=model_metadata["model_version"],
        timestamp=timestamp
    )


@app.post("/predict/batch", response_model=list[BatchPredictionResult])
def predict_batch(batch: BatchPredictionRequest):
    """Score rows independently and report their results in input order."""
    require_model()
    results = []
    for row, order in enumerate(batch.orders, start=1):
        try:
            result = predict(PredictionRequest.model_validate(order))
        except ValidationError as exc:
            errors = prediction_validation_errors(exc.errors())
            message = "; ".join(f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in errors)
            results.append(BatchPredictionResult(row=row, error=message))
        except HTTPException as exc:
            results.append(BatchPredictionResult(row=row, error=str(exc.detail)))
        else:
            results.append(BatchPredictionResult(row=row, result=result))
    return results


@app.post("/feedback/{prediction_id}", response_model=FeedbackResponse, status_code=status.HTTP_200_OK)
def submit_feedback(prediction_id: str, feedback: FeedbackRequest):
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
def monitoring_summary():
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
