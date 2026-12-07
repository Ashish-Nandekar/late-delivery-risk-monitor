"""
Data preparation for the Late Delivery Risk Predictor.

This module loads the Olist Brazilian E-Commerce dataset, performs feature engineering,
and produces a clean training table ready for modeling.

All features are computed using only information available at order placement time.
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR, FORBIDDEN_COLUMNS, FEATURES


def check_required_files() -> None:
    """Check that all required CSV files are present in data/raw/."""
    required_files = [
        "olist_orders_dataset.csv",
        "olist_order_items_dataset.csv",
        "olist_products_dataset.csv",
        "olist_customers_dataset.csv",
        "olist_sellers_dataset.csv",
        "olist_geolocation_dataset.csv"
    ]
    
    missing = []
    for filename in required_files:
        filepath = RAW_DATA_DIR / filename
        if not filepath.exists():
            missing.append(filename)
    
    if missing:
        print("\nMISSING DATA FILES")
        print("\nThe following files are required but not found in data/raw/:\n")
        for filename in missing:
            print(f"  - {filename}")
        print("\nDownload Instructions:")
        print("1. Go to: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce")
        print("2. Download the dataset (requires Kaggle account)")
        print(f"3. Extract the files listed above to: {RAW_DATA_DIR.absolute()}")
        print("\nSee data/README.md for details.")
        raise FileNotFoundError(f"Missing {len(missing)} required data files. See above for instructions.")
    
    print(f"[OK] All {len(required_files)} required data files found in {RAW_DATA_DIR}")


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great circle distance between two points on Earth in kilometers.
    
    Uses the Haversine formula. Earth radius = 6371 km.
    """
    # Convert to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
    
    # Radius of Earth in kilometers
    r = 6371
    return r * c


def load_and_aggregate_geolocation() -> pd.DataFrame:
    """
    Load geolocation data and aggregate to zip code prefix level.
    
    Returns DataFrame with columns: geolocation_zip_code_prefix, lat, lng
    Takes the median lat/lng for each zip prefix to handle multiple entries.
    """
    geo = pd.read_csv(RAW_DATA_DIR / "olist_geolocation_dataset.csv")
    
    # Aggregate by zip prefix (median coordinates)
    geo_agg = geo.groupby("geolocation_zip_code_prefix").agg({
        "geolocation_lat": "median",
        "geolocation_lng": "median"
    }).reset_index()
    
    geo_agg.columns = ["zip_code_prefix", "lat", "lng"]
    return geo_agg


def prepare_training_data() -> pd.DataFrame:
    """
    Load, merge, and engineer features for model training.
    
    Returns a DataFrame with one row per order and the following columns:
      - order_id
      - purchase_date (for temporal splitting)
      - late_delivery (target: 1 if delivered late, 0 otherwise)
      - distance_km
      - estimated_delivery_days
      - items_count
      - freight_value
      - product_category
      - customer_state
      - order_weekday
    
    Only includes orders with status='delivered' to ensure clean labels.
    """
    print("Loading datasets...")
    
    # Load main tables
    orders = pd.read_csv(RAW_DATA_DIR / "olist_orders_dataset.csv")
    order_items = pd.read_csv(RAW_DATA_DIR / "olist_order_items_dataset.csv")
    products = pd.read_csv(RAW_DATA_DIR / "olist_products_dataset.csv")
    customers = pd.read_csv(RAW_DATA_DIR / "olist_customers_dataset.csv")
    sellers = pd.read_csv(RAW_DATA_DIR / "olist_sellers_dataset.csv")
    
    print(f"  Orders: {len(orders):,}")
    print(f"  Order items: {len(order_items):,}")
    
    # Filter to delivered orders only
    orders = orders[orders["order_status"] == "delivered"].copy()
    print(f"  Delivered orders: {len(orders):,}")
    
    # Parse dates
    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["order_estimated_delivery_date"] = pd.to_datetime(orders["order_estimated_delivery_date"])
    orders["order_delivered_customer_date"] = pd.to_datetime(orders["order_delivered_customer_date"])
    
    # Olist promises a calendar date, so deliveries on that day are on time.
    orders = orders.dropna(subset=[
        "order_purchase_timestamp", "order_estimated_delivery_date", "order_delivered_customer_date"
    ])
    orders["late_delivery"] = (
        orders["order_delivered_customer_date"].dt.normalize()
        > orders["order_estimated_delivery_date"].dt.normalize()
    ).astype(int)
    orders["outcome_observed_at"] = orders["order_delivered_customer_date"]
    
    # Feature: estimated_delivery_days (known at purchase)
    orders["estimated_delivery_days"] = (
        orders["order_estimated_delivery_date"].dt.normalize()
        - orders["order_purchase_timestamp"].dt.normalize()
    ).dt.total_seconds() / 86400
    
    # Feature: order_weekday
    orders["order_weekday"] = orders["order_purchase_timestamp"].dt.dayofweek
    
    # Keep only necessary columns from orders
    orders_clean = orders[[
        "order_id",
        "customer_id",
        "order_purchase_timestamp",
        "outcome_observed_at",
        "late_delivery",
        "estimated_delivery_days",
        "order_weekday"
    ]].copy()
    
    print("\nJoining order items before aggregation...")

    # Keep each item and seller until distance is calculated. Using only the
    # first seller/product misrepresented multi-seller and multi-category orders.
    item_rows = order_items.merge(
        products[["product_id", "product_category_name"]], on="product_id", how="left"
    ).merge(
        sellers[["seller_id", "seller_zip_code_prefix"]], on="seller_id", how="left"
    )
    item_rows["product_category"] = item_rows["product_category_name"].fillna("unknown")

    df = orders_clean.merge(
        customers[["customer_id", "customer_zip_code_prefix", "customer_state"]],
        on="customer_id", how="left"
    ).merge(item_rows, on="order_id", how="inner")
    print(f"  Order items: {len(df):,}")
    
    print("\nCalculating distances...")
    
    # Load geolocation
    geo = load_and_aggregate_geolocation()
    
    # Merge customer location
    df = df.merge(
        geo.rename(columns={"zip_code_prefix": "customer_zip_code_prefix",
                            "lat": "customer_lat", "lng": "customer_lng"}),
        on="customer_zip_code_prefix",
        how="left"
    )
    
    # Merge seller location
    df = df.merge(
        geo.rename(columns={"zip_code_prefix": "seller_zip_code_prefix",
                            "lat": "seller_lat", "lng": "seller_lng"}),
        on="seller_zip_code_prefix",
        how="left"
    )
    
    # Calculate distance where coordinates are available
    has_coords = (
        df["customer_lat"].notna() & df["customer_lng"].notna() &
        df["seller_lat"].notna() & df["seller_lng"].notna()
    )
    
    df["distance_km"] = np.nan
    coords = df.loc[has_coords, ["customer_lat", "customer_lng", "seller_lat", "seller_lng"]]
    df.loc[has_coords, "distance_km"] = haversine_distance(*coords.to_numpy().T)
    
    print(f"  Distance calculated for {has_coords.sum():,} items ({has_coords.mean()*100:.1f}%)")
    
    # Aggregate item-level distances and costs back to one row per order.
    def most_common_category(values):
        modes = values.mode()
        return modes.iloc[0] if not modes.empty else "unknown"

    df = df.groupby("order_id", as_index=False).agg(
        order_purchase_timestamp=("order_purchase_timestamp", "first"),
        outcome_observed_at=("outcome_observed_at", "first"),
        late_delivery=("late_delivery", "first"),
        estimated_delivery_days=("estimated_delivery_days", "first"),
        order_weekday=("order_weekday", "first"),
        customer_state=("customer_state", "first"),
        distance_km=("distance_km", "mean"),
        items_count=("order_item_id", "count"),
        freight_value=("freight_value", "sum"),
        product_category=("product_category", most_common_category)
    )

    # Select final features
    feature_columns = [
        "order_id",
        "order_purchase_timestamp",  # For train/test split, not a feature
        "outcome_observed_at",       # For label availability, never used for inference
        "late_delivery",              # Target
        "distance_km",
        "estimated_delivery_days",
        "items_count",
        "freight_value",
        "product_category",
        "customer_state",
        "order_weekday"
    ]
    
    df_final = df[feature_columns].copy()
    
    # Drop any rows with missing target or critical features
    df_final = df_final.dropna(subset=list(FEATURES))
    df_final = df_final[
        df_final["estimated_delivery_days"].between(0, 365)
        & df_final["distance_km"].between(0, 10000)
        & df_final["freight_value"].between(0, 10000)
        & df_final["items_count"].between(1, 100)
        & (df_final["outcome_observed_at"] >= df_final["order_purchase_timestamp"])
    ]
    
    print(f"\n[OK] Final dataset: {len(df_final):,} orders with {len(FEATURES)} features")
    
    return df_final


def check_for_leakage(df: pd.DataFrame, feature_names: list) -> None:
    """
    Validate that no forbidden (post-delivery) columns appear in features or data.
    
    Raises ValueError if leakage is detected.
    """
    # Check feature names
    forbidden_in_features = [col for col in (*FORBIDDEN_COLUMNS, "outcome_observed_at") if col in feature_names]
    if forbidden_in_features:
        raise ValueError(
            f"LEAKAGE DETECTED: Forbidden columns found in features: {forbidden_in_features}. "
            f"These columns contain post-delivery information and must not be used."
        )
    
    # Check DataFrame columns (excluding order_id, timestamp, and target)
    exclude_ok = ["order_id", "order_purchase_timestamp", "late_delivery"]
    data_cols = [col for col in df.columns if col not in exclude_ok]
    forbidden_in_data = [col for col in FORBIDDEN_COLUMNS if col in data_cols]
    
    if forbidden_in_data:
        raise ValueError(
            f"LEAKAGE DETECTED: Forbidden columns found in dataset: {forbidden_in_data}. "
            f"These columns contain post-delivery information and must not be used."
        )
    
    print("[OK] Leakage check passed: no forbidden post-delivery columns detected")


def save_processed_data(df: pd.DataFrame, filename: str = "training_data.csv") -> None:
    """Save processed data to data/processed/."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / filename
    df.to_csv(output_path, index=False)
    print(f"[OK] Saved to {output_path}")


def get_class_balance(df: pd.DataFrame) -> Tuple[int, int, float]:
    """
    Calculate class balance for the target variable.
    
    Returns:
        (n_low_risk, n_late, late_rate)
    """
    n_late = df["late_delivery"].sum()
    n_total = len(df)
    n_low_risk = n_total - n_late
    late_rate = n_late / n_total
    
    return n_low_risk, n_late, late_rate


if __name__ == "__main__":
    print("=" * 60)
    print("Late Delivery Risk Predictor - Data Preparation")
    print("=" * 60)
    
    # Check for required files
    check_required_files()
    
    # Prepare data
    print("\nPreparing training data...")
    df = prepare_training_data()
    
    # Check class balance
    n_low_risk, n_late, late_rate = get_class_balance(df)
    print("\nClass Balance:")
    print(f"  Low risk (on-time): {n_low_risk:,} ({(1-late_rate)*100:.1f}%)")
    print(f"  Late delivery:      {n_late:,} ({late_rate*100:.1f}%)")
    
    # Leakage check
    feature_names = list(FEATURES)
    print("\nRunning leakage check...")
    check_for_leakage(df, feature_names)
    
    # Save
    print("\nSaving processed data...")
    save_processed_data(df)
    
    print("\n" + "=" * 60)
    print("[OK] Data preparation complete!")
    print("=" * 60)
