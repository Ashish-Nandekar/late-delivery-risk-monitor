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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, auc, precision_score, recall_score
)

from src.config import (
    PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR,
    TRAIN_TEST_SPLIT_DATE, RANDOM_STATE, MODEL_VERSION,
    MODEL_PATH, MODEL_METADATA_PATH
)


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
    
    print(f"✓ Loaded {len(df):,} orders from {data_path}")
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
    feature_cols = [col for col in df.columns 
                    if col not in ["order_id", "order_purchase_timestamp", "late_delivery"]]
    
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
        baseline_stats["numeric_stats"][feature] = {
            "mean": float(X[feature].mean()),
            "std": float(X[feature].std())
        }
    
    # Categorical features: category proportions
    for feature in categorical_features:
        value_counts = X[feature].value_counts(normalize=True)
        baseline_stats["categorical_stats"][feature] = {
            str(cat): float(prop) for cat, prop in value_counts.items()
        }
    
    return baseline_stats


def build_pipeline(numeric_features: list, categorical_features: list) -> Pipeline:
    """
    Build a scikit-learn Pipeline with preprocessing and logistic regression.
    
    Uses StandardScaler for numeric features, OneHotEncoder for categorical.
    Applies class_weight='balanced' to handle class imbalance.
    """
    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features)
        ]
    )
    
    # Pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=1000
        ))
    ])
    
    return pipeline


def evaluate_model(pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, 
                   test_df: pd.DataFrame) -> dict:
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
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # Naive baseline: always predict low_risk (class 0)
    baseline_accuracy = (y_test == 0).mean()
    
    # Metrics
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, 
                                   target_names=["low_risk", "late_risk"],
                                   output_dict=True)
    
    roc_auc = roc_auc_score(y_test, y_proba)
    
    # PR-AUC
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall_curve, precision_curve)
    
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    
    metrics = {
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "precision": float(precision),
        "recall": float(recall),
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
    print("  → This is what a naive model would achieve")
    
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
    print(f"\n✓ Model saved to {MODEL_PATH}")
    
    # Save metadata
    with open(MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"✓ Metadata saved to {MODEL_METADATA_PATH}")


def save_evaluation_report(metrics: dict, output_path: Path) -> None:
    """Save evaluation report as JSON."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)
    
    print(f"✓ Evaluation report saved to {output_path}")


def main():
    """Main training pipeline."""
    print("=" * 60)
    print("Late Delivery Risk Predictor - Model Training")
    print("=" * 60)
    
    # Load data
    df = load_training_data()
    
    # Temporal split
    X_train, X_test, y_train, y_test, train_df, test_df = temporal_split(
        df, TRAIN_TEST_SPLIT_DATE
    )
    
    # Define features
    numeric_features = ["distance_km", "estimated_delivery_days", "items_count", "freight_value", "order_weekday"]
    categorical_features = ["product_category", "customer_state"]
    
    print(f"\nFeatures:")
    print(f"  Numeric:      {numeric_features}")
    print(f"  Categorical:  {categorical_features}")
    
    # Build pipeline
    print("\nBuilding pipeline...")
    print("  - StandardScaler for numeric features")
    print("  - OneHotEncoder for categorical features")
    print("  - LogisticRegression with class_weight='balanced'")
    
    pipeline = build_pipeline(numeric_features, categorical_features)
    
    # Train
    print("\nTraining model...")
    pipeline.fit(X_train, y_train)
    print("✓ Training complete")
    
    # Evaluate
    print("\nEvaluating on test set...")
    metrics = evaluate_model(pipeline, X_test, y_test, test_df)
    print_evaluation(metrics)
    
    # Compute baseline statistics for drift detection
    print("\nComputing baseline statistics for drift detection...")
    baseline_stats = compute_baseline_statistics(X_train, y_train, categorical_features, numeric_features)
    
    # Prepare metadata
    metadata = {
        "model_version": MODEL_VERSION,
        "created_at": datetime.now().isoformat(),
        "train_test_split_date": TRAIN_TEST_SPLIT_DATE,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "train_date_range": {
            "start": train_df["order_purchase_timestamp"].min().isoformat(),
            "end": train_df["order_purchase_timestamp"].max().isoformat()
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
            "low_risk": int((y_train == 0).sum()),
            "late_risk": int((y_train == 1).sum()),
            "late_rate": float(y_train.mean())
        },
        "baseline_statistics": baseline_stats,
        "metrics": metrics,
        "allowed_categories": {
            feature: list(X_train[feature].unique())
            for feature in categorical_features
        }
    }
    
    # Save model and metadata
    save_model_and_metadata(pipeline, metadata)
    
    # Save evaluation report
    report_path = REPORTS_DIR / f"{MODEL_VERSION}_evaluation.json"
    save_evaluation_report(metrics, report_path)
    
    print("\n" + "=" * 60)
    print("✓ Training pipeline complete!")
    print("=" * 60)
    print(f"\nModel: {MODEL_PATH}")
    print(f"Metadata: {MODEL_METADATA_PATH}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
