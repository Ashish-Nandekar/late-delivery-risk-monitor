"""
Monitoring module for the Late Delivery Risk Predictor.

Provides drift detection, performance metrics, and monitoring summaries.
"""
import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from src.database import (
    get_all_predictions, 
    get_predictions_with_feedback,
    get_recent_predictions,
    get_prediction_stats,
    get_rejection_counts
)
from src.config import (
    PSI_THRESHOLD, CATEGORICAL_DRIFT_THRESHOLD,
    PREDICTION_SHIFT_THRESHOLD, PREDICTION_SHIFT_WINDOW,
    MIN_FEEDBACK_FOR_METRICS, MODEL_METADATA_PATH, DB_PATH
)


def load_baseline_statistics() -> Dict[str, Any]:
    """Load baseline statistics from model metadata."""
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {MODEL_METADATA_PATH}. "
            "Train the model first with 'python -m src.train'"
        )
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    
    return metadata["baseline_statistics"]


def calculate_psi(baseline_mean: float, baseline_std: float, 
                  current_values: List[float]) -> float:
    """
    Calculate Population Stability Index (PSI) for a numeric feature.
    
    Compares the distribution of current values against baseline statistics.
    Uses 10 equal-width bins based on baseline mean ± 3 std deviations.
    
    PSI = sum((current_pct - baseline_pct) * ln(current_pct / baseline_pct))
    
    Args:
        baseline_mean: Mean from training data
        baseline_std: Std deviation from training data
        current_values: Recent prediction feature values
    
    Returns:
        PSI value (0 = no drift, >0.1 = significant drift)
    """
    if len(current_values) == 0:
        return 0.0
    
    # Define bins: mean ± 3 std, divided into 10 bins
    lower_bound = baseline_mean - 3 * baseline_std
    upper_bound = baseline_mean + 3 * baseline_std
    bins = np.linspace(lower_bound, upper_bound, 11)
    
    # For baseline, assume normal distribution
    # Approximate baseline percentages per bin using normal distribution
    from scipy import stats
    baseline_dist = stats.norm(baseline_mean, baseline_std)
    baseline_percentages = []
    for i in range(len(bins) - 1):
        pct = baseline_dist.cdf(bins[i + 1]) - baseline_dist.cdf(bins[i])
        baseline_percentages.append(max(pct, 0.0001))  # Avoid zero
    
    # Normalize to sum to 1
    baseline_percentages = np.array(baseline_percentages)
    baseline_percentages = baseline_percentages / baseline_percentages.sum()
    
    # Calculate current distribution
    current_counts, _ = np.histogram(current_values, bins=bins)
    current_percentages = current_counts / len(current_values)
    current_percentages = np.maximum(current_percentages, 0.0001)  # Avoid zero
    
    # Calculate PSI
    psi = np.sum((current_percentages - baseline_percentages) * 
                 np.log(current_percentages / baseline_percentages))
    
    return float(psi)


def calculate_categorical_drift(baseline_proportions: Dict[str, float],
                                current_values: List[str]) -> Tuple[float, str]:
    """
    Calculate drift for a categorical feature.
    
    Compares category proportions between baseline and current data.
    
    Args:
        baseline_proportions: {category: proportion} from training
        current_values: Recent prediction feature values
    
    Returns:
        (max_drift, status) where:
        - max_drift: Maximum absolute proportion change across categories
        - status: "stable" or "drift_detected"
    """
    if len(current_values) == 0:
        return 0.0, "stable"
    
    # Calculate current proportions
    from collections import Counter
    current_counts = Counter(current_values)
    total = len(current_values)
    current_proportions = {cat: count / total for cat, count in current_counts.items()}
    
    # Calculate maximum drift
    max_drift = 0.0
    for category in set(list(baseline_proportions.keys()) + list(current_proportions.keys())):
        baseline_prop = baseline_proportions.get(category, 0.0)
        current_prop = current_proportions.get(category, 0.0)
        drift = abs(current_prop - baseline_prop)
        max_drift = max(max_drift, drift)
    
    status = "drift_detected" if max_drift > CATEGORICAL_DRIFT_THRESHOLD else "stable"
    
    return float(max_drift), status


def detect_input_drift(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Detect input drift across all monitored features.
    
    Returns:
        {
            "numeric_features": {
                "feature_name": {
                    "psi": float,
                    "status": "stable" | "drift_detected",
                    "sample_size": int
                }
            },
            "categorical_features": {
                "feature_name": {
                    "max_drift": float,
                    "status": "stable" | "drift_detected",
                    "sample_size": int
                }
            }
        }
    """
    # Load baseline statistics
    baseline_stats = load_baseline_statistics()
    
    # Get recent predictions
    recent = get_recent_predictions(PREDICTION_SHIFT_WINDOW, db_path)
    
    if len(recent) == 0:
        return {
            "numeric_features": {},
            "categorical_features": {},
            "message": "No predictions available for drift detection"
        }
    
    drift_report = {
        "numeric_features": {},
        "categorical_features": {}
    }
    
    # Numeric features
    numeric_features = ["distance_km", "estimated_delivery_days"]
    for feature in numeric_features:
        values = [pred[feature] for pred in recent if pred[feature] is not None]
        
        if len(values) == 0:
            continue
        
        baseline = baseline_stats["numeric_stats"].get(feature, {})
        if not baseline:
            continue
        
        psi = calculate_psi(
            baseline["mean"],
            baseline["std"],
            values
        )
        
        drift_report["numeric_features"][feature] = {
            "psi": round(psi, 4),
            "status": "drift_detected" if psi > PSI_THRESHOLD else "stable",
            "sample_size": len(values)
        }
    
    # Categorical features
    categorical_features = ["product_category", "customer_state"]
    for feature in categorical_features:
        values = [pred[feature] for pred in recent if pred[feature] is not None]
        
        if len(values) == 0:
            continue
        
        baseline_proportions = baseline_stats["categorical_stats"].get(feature, {})
        if not baseline_proportions:
            continue
        
        max_drift, status = calculate_categorical_drift(baseline_proportions, values)
        
        drift_report["categorical_features"][feature] = {
            "max_drift": round(max_drift, 4),
            "status": status,
            "sample_size": len(values)
        }
    
    return drift_report


def detect_prediction_shift(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Detect prediction shift (change in late_risk rate).
    
    Compares recent predictions against baseline late delivery rate.
    
    Returns:
        {
            "baseline_late_rate": float,
            "recent_late_rate": float,
            "difference": float,
            "threshold": float,
            "status": "stable" | "shift_detected",
            "sample_size": int,
            "explanation": str
        }
    """
    # Load baseline
    baseline_stats = load_baseline_statistics()
    baseline_late_rate = baseline_stats["baseline_late_rate"]
    
    # Get recent predictions
    recent = get_recent_predictions(PREDICTION_SHIFT_WINDOW, db_path)
    
    if len(recent) == 0:
        return {
            "baseline_late_rate": baseline_late_rate,
            "recent_late_rate": None,
            "difference": None,
            "threshold": PREDICTION_SHIFT_THRESHOLD,
            "status": "insufficient_data",
            "sample_size": 0,
            "explanation": "No predictions available. Make predictions to monitor shift."
        }
    
    # Calculate recent late_risk rate
    late_risk_count = sum(1 for pred in recent if pred["prediction"] == "late_risk")
    recent_late_rate = late_risk_count / len(recent)
    
    # Calculate difference
    difference = abs(recent_late_rate - baseline_late_rate)
    
    # Determine status
    if difference > PREDICTION_SHIFT_THRESHOLD:
        status = "shift_detected"
        explanation = (
            f"Recent late_risk rate ({recent_late_rate:.1%}) differs from baseline "
            f"({baseline_late_rate:.1%}) by {difference:.1%}. This exceeds the {PREDICTION_SHIFT_THRESHOLD:.1%} threshold. "
            f"Investigate whether input conditions have changed (e.g., longer distances, shorter delivery promises)."
        )
    else:
        status = "stable"
        explanation = (
            f"Recent late_risk rate ({recent_late_rate:.1%}) is close to baseline "
            f"({baseline_late_rate:.1%}), within {PREDICTION_SHIFT_THRESHOLD:.1%} threshold."
        )
    
    return {
        "baseline_late_rate": round(baseline_late_rate, 4),
        "recent_late_rate": round(recent_late_rate, 4),
        "difference": round(difference, 4),
        "threshold": PREDICTION_SHIFT_THRESHOLD,
        "status": status,
        "sample_size": len(recent),
        "explanation": explanation
    }


def calculate_performance_metrics(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Calculate precision, recall, and confusion matrix from feedback.
    
    Only uses predictions that have received feedback.
    
    Returns:
        {
            "feedback_count": int,
            "precision": float | None,
            "recall": float | None,
            "confusion_matrix": [[int, int], [int, int]] | None,
            "message": str | None
        }
    """
    # Get predictions with feedback
    with_feedback = get_predictions_with_feedback(db_path)
    
    feedback_count = len(with_feedback)
    
    # Check minimum feedback
    if feedback_count < MIN_FEEDBACK_FOR_METRICS:
        return {
            "feedback_count": feedback_count,
            "precision": None,
            "recall": None,
            "confusion_matrix": None,
            "message": f"Insufficient feedback (n={feedback_count}, minimum={MIN_FEEDBACK_FOR_METRICS}). "
                      f"Submit more feedback to compute performance metrics."
        }
    
    # Extract predictions and actuals
    y_pred = [1 if pred["prediction"] == "late_risk" else 0 for pred in with_feedback]
    y_true = [pred["late_delivery"] for pred in with_feedback]
    
    # Check for single class
    unique_true = set(y_true)
    unique_pred = set(y_pred)
    
    if len(unique_true) == 1:
        return {
            "feedback_count": feedback_count,
            "precision": None,
            "recall": None,
            "confusion_matrix": None,
            "message": f"Only one class present in feedback (all {'late' if unique_true.pop() == 1 else 'on-time'}). "
                      f"Need examples of both outcomes to compute metrics."
        }
    
    # Calculate confusion matrix
    # [[TN, FP], [FN, TP]]
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    
    confusion_matrix = [[tn, fp], [fn, tp]]
    
    # Calculate precision and recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    return {
        "feedback_count": feedback_count,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "confusion_matrix": confusion_matrix,
        "message": None
    }


def get_monitoring_summary(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """
    Generate complete monitoring summary.
    
    Returns:
        {
            "prediction_stats": {...},
            "input_quality": {...},
            "prediction_shift": {...},
            "input_drift": {...},
            "performance_metrics": {...}
        }
    """
    # Prediction statistics
    pred_stats = get_prediction_stats(db_path)
    
    # Calculate percentages
    total = pred_stats["total_predictions"]
    if total > 0:
        late_pct = pred_stats["late_risk_count"] / total
        low_pct = pred_stats["low_risk_count"] / total
    else:
        late_pct = 0.0
        low_pct = 0.0
    
    prediction_stats = {
        "total_predictions": total,
        "late_risk_count": pred_stats["late_risk_count"],
        "late_risk_percentage": round(late_pct, 4),
        "low_risk_count": pred_stats["low_risk_count"],
        "low_risk_percentage": round(low_pct, 4)
    }
    
    # Input quality (rejections)
    rejection_counts = get_rejection_counts(db_path)
    
    # Prediction shift
    prediction_shift = detect_prediction_shift(db_path)
    
    # Input drift
    input_drift = detect_input_drift(db_path)
    
    # Performance metrics
    performance = calculate_performance_metrics(db_path)
    
    return {
        "prediction_stats": prediction_stats,
        "input_quality": {
            "rejection_counts": rejection_counts,
            "total_rejections": sum(rejection_counts.values())
        },
        "prediction_shift": prediction_shift,
        "input_drift": input_drift,
        "performance_metrics": performance
    }


if __name__ == "__main__":
    print("=" * 60)
    print("Monitoring Summary")
    print("=" * 60)
    
    summary = get_monitoring_summary()
    
    print("\n📊 Prediction Statistics:")
    print(f"  Total: {summary['prediction_stats']['total_predictions']}")
    print(f"  Late risk: {summary['prediction_stats']['late_risk_count']} "
          f"({summary['prediction_stats']['late_risk_percentage']:.1%})")
    print(f"  Low risk: {summary['prediction_stats']['low_risk_count']} "
          f"({summary['prediction_stats']['low_risk_percentage']:.1%})")
    
    print("\n🚫 Input Quality:")
    print(f"  Total rejections: {summary['input_quality']['total_rejections']}")
    for issue_type, count in summary['input_quality']['rejection_counts'].items():
        if count > 0:
            print(f"    {issue_type}: {count}")
    
    print("\n📈 Prediction Shift:")
    shift = summary['prediction_shift']
    print(f"  Status: {shift['status']}")
    print(f"  {shift['explanation']}")
    
    print("\n🔍 Input Drift:")
    drift = summary['input_drift']
    for feature, info in drift.get('numeric_features', {}).items():
        print(f"  {feature}: PSI={info['psi']:.4f} ({info['status']})")
    for feature, info in drift.get('categorical_features', {}).items():
        print(f"  {feature}: max_drift={info['max_drift']:.4f} ({info['status']})")
    
    print("\n✅ Performance Metrics:")
    perf = summary['performance_metrics']
    if perf['message']:
        print(f"  {perf['message']}")
    else:
        print(f"  Feedback count: {perf['feedback_count']}")
        print(f"  Precision: {perf['precision']:.4f}")
        print(f"  Recall: {perf['recall']:.4f}")
        print(f"  Confusion matrix: {perf['confusion_matrix']}")
