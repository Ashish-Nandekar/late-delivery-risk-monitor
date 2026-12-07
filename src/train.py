"""
Model training for the Late Delivery Risk Predictor.

Trains a scikit-learn Pipeline with preprocessing and classification,
evaluates performance, and saves the model artifact with metadata.
"""
import pandas as pd
import numpy as np
import json
import joblib
from pathlib import Path
from datetime import datetime
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, auc, precision_score, recall_score,
    brier_score_loss, average_precision_score
)

from src.config import (
    PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR,
    TRAIN_TEST_SPLIT_DATE, RANDOM_STATE, MODEL_VERSION,
    MODEL_PATH, MODEL_METADATA_PATH, FEATURES, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    VALIDATION_START_DATE
)
from src.data_prep import check_for_leakage


def load_training_data() -> pd.DataFrame:
    """Load the processed training data."""
    data_path = PROCESSED_DATA_DIR / "training_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"Training data not found at {data_path}. "
            "Run 'python -m src.data_prep' first."
        )
    
    df = pd.read_csv(data_path)
    df["order_purchase_timestamp"] = pd.to_datetime(df["order_purchase_timestamp"])
    if "outcome_observed_at" not in df:
        raise ValueError("Regenerate training data with 'python -m src.data_prep' to get label dates.")
    df["outcome_observed_at"] = pd.to_datetime(df["outcome_observed_at"])
    check_for_leakage(df, FEATURES)
    
    print(f"[OK] Loaded {len(df):,} orders from {data_path}")
    return df


def temporal_split(df: pd.DataFrame, split_date: str) -> tuple:
    """
    Split data by date: orders before split_date for training, after for testing.
    
    Returns: X_train, X_test, y_train, y_test, train_df, test_df
    """
    split_dt = pd.to_datetime(split_date)
    
    train_mask = df["order_purchase_timestamp"] < split_dt
    train_df = df[train_mask].copy()
    test_df = df[~train_mask].copy()
    
    # Separate features and target
    feature_cols = list(FEATURES)
    if train_df.empty or test_df["late_delivery"].nunique() != 2:
        raise ValueError("The test period needs both classes and the earlier training period needs orders.")
    
    X_train = train_df[feature_cols]
    y_train = train_df["late_delivery"]
    
    X_test = test_df[feature_cols]
    y_test = test_df["late_delivery"]
    
    print(f"\nTemporal Split (cutoff: {split_date}):")
    print(f"  Training:   {len(X_train):,} orders ({train_df['order_purchase_timestamp'].min().date()} to {train_df['order_purchase_timestamp'].max().date()})")
    print(f"  Test:       {len(X_test):,} orders ({test_df['order_purchase_timestamp'].min().date()} to {test_df['order_purchase_timestamp'].max().date()})")
    
    return X_train, X_test, y_train, y_test, train_df, test_df


def compute_baseline_statistics(X: pd.DataFrame, y: pd.Series, categorical_features: list, numeric_features: list) -> dict:
    """
    Compute baseline statistics for drift detection.
    
    Returns dict with:
      - numeric_stats: {feature: {mean, std}}
      - categorical_stats: {feature: {category: proportion}}
      - baseline_late_rate: proportion of late deliveries
    """
    baseline_stats = {
        "numeric_stats": {},
        "categorical_stats": {},
        "baseline_late_rate": float(y.mean())
    }
    
    # Numeric features: mean and std
    for feature in numeric_features:
        values = X[feature].to_numpy()
        cut_points = np.unique(np.quantile(values, np.arange(1, 10) / 10))
        counts, _ = np.histogram(values, bins=[-np.inf, *cut_points, np.inf])
        baseline_stats["numeric_stats"][feature] = {
            "mean": float(X[feature].mean()),
            "std": float(X[feature].std()),
            "cut_points": cut_points.tolist(),
            "bin_proportions": (counts / len(values)).tolist(),
        }
    
    # Categorical features: category proportions
    for feature in categorical_features:
        value_counts = X[feature].value_counts(normalize=True)
        baseline_stats["categorical_stats"][feature] = {
            str(cat): float(prop) for cat, prop in value_counts.items()
        }
    
    return baseline_stats


def build_pipeline(numeric_features: list, categorical_features: list,
                   classifier=None, nonlinear=False) -> Pipeline:
    """
    Build a scikit-learn Pipeline with preprocessing and logistic regression.
    
    Uses StandardScaler for numeric features, OneHotEncoder for categorical.
    Leaves class priors intact so predict_proba can represent the observed
    event rate. The operating threshold is selected separately on validation data.
    """
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ] + ([
            ("splines", SplineTransformer(n_knots=5, degree=2, knots="quantile"),
             ["distance_km", "estimated_delivery_days", "freight_value"])
        ] if nonlinear else [])
    )
    
    # Pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", classifier if classifier is not None else LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000
        ))
    ])
    
    return pipeline


def select_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the F1-maximizing threshold using a held-out validation set."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series,
                   threshold: float, reference_late_rate: float) -> dict:
    """
    Evaluate the model and return metrics.
    
    Returns dict with:
      - confusion_matrix
      - classification_report
      - roc_auc
      - pr_auc
      - precision
      - recall
      - baseline_accuracy (always predict low_risk)
    """
    # Predictions
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    
    # Naive baseline: always predict low_risk (class 0)
    baseline_accuracy = (y_test == 0).mean()
    
    # Metrics
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, 
                                   target_names=["low_risk", "late_risk"],
                                   output_dict=True, zero_division=0)
    
    roc_auc = roc_auc_score(y_test, y_proba)
    
    # PR-AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall_curve, precision_curve)
    
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    
    metrics = {
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "average_precision": float(average_precision_score(y_test, y_proba)),
        "precision": float(precision),
        "recall": float(recall),
        "brier_score": float(brier_score_loss(y_test, y_proba)),
        "constant_brier_score": float(brier_score_loss(
            y_test, np.full(len(y_test), reference_late_rate)
        )),
        "decision_threshold": float(threshold),
        "baseline_accuracy": float(baseline_accuracy),
        "test_size": len(y_test),
        "test_late_rate": float(y_test.mean())
    }
    
    return metrics


def print_evaluation(metrics: dict) -> None:
    """Print evaluation results to console."""
    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)
    
    print("\nClass Balance (Test Set):")
    late_rate = metrics["test_late_rate"]
    print(f"  Low risk (on-time): {(1-late_rate)*100:.1f}%")
    print(f"  Late delivery:      {late_rate*100:.1f}%")
    
    print("\nBaseline (always predict 'low_risk'):")
    print(f"  Accuracy: {metrics['baseline_accuracy']*100:.1f}%")
    
    print("\nModel Performance:")
    print(f"  ROC-AUC:    {metrics['roc_auc']:.3f}")
    print(f"  PR-AUC:     {metrics['pr_auc']:.3f}")
    print(f"  Precision:  {metrics['precision']:.3f} (of predicted late, how many are actually late)")
    print(f"  Recall:     {metrics['recall']:.3f} (of actually late, how many we catch)")
    
    print("\nConfusion Matrix:")
    cm = np.array(metrics["confusion_matrix"])
    print(f"                 Predicted")
    print(f"                 Low Risk  Late Risk")
    print(f"  Actual Low     {cm[0,0]:8d}  {cm[0,1]:8d}")
    print(f"  Actual Late    {cm[1,0]:8d}  {cm[1,1]:8d}")
    
    print("\nClassification Report:")
    report = metrics["classification_report"]
    for label in ["low_risk", "late_risk"]:
        if label in report:
            print(f"  {label:12s}  precision: {report[label]['precision']:.3f}  "
                  f"recall: {report[label]['recall']:.3f}  "
                  f"f1-score: {report[label]['f1-score']:.3f}")
    
    print("\n" + "=" * 60)


def save_model_and_metadata(pipeline: Pipeline, metadata: dict) -> None:
    """Save the trained pipeline and its metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save pipeline
    joblib.dump(pipeline, MODEL_PATH)
    print(f"\n[OK] Model saved to {MODEL_PATH}")
    
    # Save metadata
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[OK] Metadata saved to {MODEL_METADATA_PATH}")


def save_evaluation_report(metrics: dict, output_path: Path) -> None:
    """Save evaluation report as JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"[OK] Evaluation report saved to {output_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Late Delivery Risk Predictor - Model Training")
    print("=" * 60)
    
    # Load data
    df = load_training_data()
    
    # Temporal split
    _, X_test, _, y_test, train_df, test_df = temporal_split(
        df, TRAIN_TEST_SPLIT_DATE
    )
    
    # Define features
    numeric_features = list(NUMERIC_FEATURES)
    categorical_features = list(CATEGORICAL_FEATURES)
    
    print(f"\nFeatures:")
    print(f"  Numeric:      {numeric_features}")
    print(f"  Categorical:  {categorical_features}")
    
    validation_start = pd.Timestamp(VALIDATION_START_DATE)
    test_start = pd.Timestamp(TRAIN_TEST_SPLIT_DATE)
    # Leave a buffer near each cutoff so recently purchased orders with slower
    # outcomes are less likely to be underrepresented.
    buffer = pd.Timedelta(days=30)
    fit_df = train_df[
        (train_df["order_purchase_timestamp"] < validation_start - buffer)
        & (train_df["outcome_observed_at"] < validation_start)
    ]
    validation_df = train_df[
        train_df["order_purchase_timestamp"].between(
            validation_start, test_start - buffer, inclusive="left"
        )
        & (train_df["outcome_observed_at"] < test_start)
    ]
    X_fit, y_fit = fit_df[list(FEATURES)], fit_df["late_delivery"]
    X_validation = validation_df[list(FEATURES)]
    y_validation = validation_df["late_delivery"]
    if y_fit.nunique() != 2 or y_validation.nunique() != 2:
        raise ValueError("Fit and validation periods each need both classes with known outcomes.")

    candidates = {
        "logistic_regression": build_pipeline(numeric_features, categorical_features),
        "logistic_splines": build_pipeline(numeric_features, categorical_features, nonlinear=True),
        "gradient_boosting": build_pipeline(
            numeric_features, categorical_features,
            HistGradientBoostingClassifier(
                max_iter=150, max_leaf_nodes=15, min_samples_leaf=60,
                l2_regularization=5, early_stopping=False, random_state=RANDOM_STATE
            ),
        ),
    }
    validation_metrics = {}
    validation_scores = {}
    for name, candidate in candidates.items():
        candidate.fit(X_fit, y_fit)
        scores = candidate.predict_proba(X_validation)[:, 1]
        validation_scores[name] = scores
        validation_metrics[name] = float(average_precision_score(y_validation, scores))
        print(f"Validation average precision ({name}): {validation_metrics[name]:.4f}")

    selected = max(validation_metrics, key=validation_metrics.get)
    pipeline = candidates[selected]
    scores = validation_scores[selected]
    threshold = select_threshold(y_validation, scores)
    print(f"Selected validation F1 threshold: {threshold:.4f}")
    
    # Evaluate
    print("\nEvaluating on test set...")
    metrics = evaluate_model(pipeline, X_test, y_test, threshold, y_fit.mean())
    logistic_name = "logistic_regression"
    logistic_threshold = select_threshold(y_validation, validation_scores[logistic_name])
    metrics["logistic_baseline"] = evaluate_model(
        candidates[logistic_name], X_test, y_test, logistic_threshold, y_fit.mean()
    )
    metrics["validation_average_precision"] = validation_metrics
    metrics["selected_model"] = selected
    print_evaluation(metrics)
    
    # Compute baseline statistics for drift detection
    print("\nComputing baseline statistics for drift detection...")
    baseline_stats = compute_baseline_statistics(X_fit, y_fit, categorical_features, numeric_features)
    baseline_stats["baseline_alert_rate"] = float((scores >= threshold).mean())
    sample_order = np.argsort(pipeline.predict_proba(X_fit)[:, 1], kind="stable")
    examples = {
        label: X_fit.iloc[sample_order[int(percentile * (len(X_fit) - 1))]].to_dict()
        for label, percentile in [("Lower score", 0.2), ("Typical score", 0.5), ("Higher score", 0.97)]
    }
    
    # Prepare metadata
    metadata = {
        "model_version": MODEL_VERSION,
        "model_type": selected,
        "examples": examples,
        "training_region": "Brazil",
        "training_data_source": "Olist Brazilian E-Commerce dataset",
        "probability_calibrated": False,
        "created_at": datetime.now().isoformat(),
        "train_test_split_date": TRAIN_TEST_SPLIT_DATE,
        "train_size": len(X_fit),
        "validation_size": len(X_validation),
        "decision_threshold": threshold,
        "test_size": len(X_test),
        "train_date_range": {
            "start": fit_df["order_purchase_timestamp"].min().isoformat(),
            "end": fit_df["order_purchase_timestamp"].max().isoformat()
        },
        "test_date_range": {
            "start": test_df["order_purchase_timestamp"].min().isoformat(),
            "end": test_df["order_purchase_timestamp"].max().isoformat()
        },
        "features": {
            "numeric": numeric_features,
            "categorical": categorical_features,
            "all": numeric_features + categorical_features
        },
        "class_balance_train": {
            "low_risk": int((y_fit == 0).sum()),
            "late_risk": int((y_fit == 1).sum()),
            "late_rate": float(y_fit.mean())
        },
        "baseline_statistics": baseline_stats,
        "metrics": metrics,
        "allowed_categories": {
            feature: list(X_fit[feature].unique())
            for feature in categorical_features
        }
    }
    
    # Save model and metadata
    save_model_and_metadata(pipeline, metadata)
    
    # Save evaluation report
    report_path = REPORTS_DIR / f"{MODEL_VERSION}_evaluation.json"
    save_evaluation_report(metrics, report_path)
    
    print("\n" + "=" * 60)
    print("[OK] Training pipeline complete!")
    print("=" * 60)
    print(f"\nModel: {MODEL_PATH}")
    print(f"Metadata: {MODEL_METADATA_PATH}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
