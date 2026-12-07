"""
Simulator for demonstrating monitoring and drift detection.

Generates synthetic prediction requests in two modes:
1. Normal traffic - sampled from training distribution
2. Shifted traffic - deliberately modified to trigger drift alerts
"""
import requests
import time
import random
import json
from pathlib import Path
from typing import List, Dict, Any

from src.config import API_HOST, API_PORT, MODEL_METADATA_PATH


def load_training_distribution() -> Dict[str, Any]:
    """Load baseline statistics from model metadata."""
    if not MODEL_METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found. Train the model first with 'python -m src.train'"
        )
    
    with open(MODEL_METADATA_PATH, "r") as f:
        metadata = json.load(f)
    
    return {
        "numeric_stats": metadata["baseline_statistics"]["numeric_stats"],
        "categorical_stats": metadata["baseline_statistics"]["categorical_stats"],
        "allowed_categories": metadata["allowed_categories"]
    }


def generate_normal_sample(distribution: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a sample from the normal (training) distribution.
    
    Uses baseline mean/std for numeric features and proportions for categorical.
    """
    import numpy as np
    
    # Numeric features
    distance_km = max(0, np.random.normal(
        distribution["numeric_stats"]["distance_km"]["mean"],
        distribution["numeric_stats"]["distance_km"]["std"]
    ))
    
    estimated_delivery_days = max(0, np.random.normal(
        distribution["numeric_stats"]["estimated_delivery_days"]["mean"],
        distribution["numeric_stats"]["estimated_delivery_days"]["std"]
    ))
    
    items_count = max(1, int(np.random.lognormal(0, 0.5)))  # Typically 1-3 items
    freight_value = max(0, np.random.gamma(2, 10))  # Skewed distribution
    order_weekday = random.randint(0, 6)
    
    # Categorical features - sample based on proportions
    product_categories = list(distribution["categorical_stats"]["product_category"].keys())
    category_probs = list(distribution["categorical_stats"]["product_category"].values())
    product_category = np.random.choice(product_categories, p=np.array(category_probs) / sum(category_probs))
    
    states = list(distribution["categorical_stats"]["customer_state"].keys())
    state_probs = list(distribution["categorical_stats"]["customer_state"].values())
    customer_state = np.random.choice(states, p=np.array(state_probs) / sum(state_probs))
    
    return {
        "distance_km": round(distance_km, 2),
        "estimated_delivery_days": round(estimated_delivery_days, 1),
        "items_count": min(items_count, 10),
        "freight_value": round(freight_value, 2),
        "product_category": product_category,
        "customer_state": customer_state,
        "order_weekday": order_weekday
    }


def generate_shifted_sample(distribution: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a sample with DELIBERATE SHIFT to trigger drift alerts.
    
    Modifications:
    - Increased distance (mean +50%)
    - Decreased delivery promises (mean -30%)
    - Shifted category distribution (one dominant category)
    """
    import numpy as np
    
    # Shifted numeric features
    distance_km = max(0, np.random.normal(
        distribution["numeric_stats"]["distance_km"]["mean"] * 1.5,  # 50% longer distances
        distribution["numeric_stats"]["distance_km"]["std"]
    ))
    
    estimated_delivery_days = max(1, np.random.normal(
        distribution["numeric_stats"]["estimated_delivery_days"]["mean"] * 0.7,  # 30% shorter promises
        distribution["numeric_stats"]["estimated_delivery_days"]["std"]
    ))
    
    items_count = max(1, int(np.random.lognormal(0.5, 0.5)))  # Slightly more items
    freight_value = max(0, np.random.gamma(2.5, 10))
    order_weekday = random.randint(0, 6)
    
    # Make the rarest supported category dominant, including for Olist codes.
    product_categories = list(distribution["categorical_stats"]["product_category"].keys())
    if len(product_categories) > 1:
        dominant = min(product_categories, key=distribution["categorical_stats"]["product_category"].get)
        category_probs = [0.6 if cat == dominant else 0.4 / (len(product_categories) - 1)
                         for cat in product_categories]
    else:
        category_probs = [1.0 / len(product_categories)] * len(product_categories)
    
    product_category = np.random.choice(product_categories, p=category_probs)
    
    # States remain similar
    states = list(distribution["categorical_stats"]["customer_state"].keys())
    state_probs = list(distribution["categorical_stats"]["customer_state"].values())
    customer_state = np.random.choice(states, p=np.array(state_probs) / sum(state_probs))
    
    return {
        "distance_km": round(distance_km, 2),
        "estimated_delivery_days": round(estimated_delivery_days, 1),
        "items_count": min(items_count, 10),
        "freight_value": round(freight_value, 2),
        "product_category": product_category,
        "customer_state": customer_state,
        "order_weekday": order_weekday
    }


def send_prediction(sample: Dict[str, Any], api_url: str) -> bool:
    """Send a prediction request to the API."""
    try:
        response = requests.post(f"{api_url}/predict", json=sample, timeout=5)
        return response.status_code == 200
    except Exception as e:
        print(f"  ✗ Request failed: {e}")
        return False


def simulate_traffic(mode: str, count: int, delay: float = 0.1):
    """
    Simulate prediction traffic.
    
    Args:
        mode: "normal" or "shifted"
        count: Number of predictions to send
        delay: Delay between requests in seconds
    """
    api_url = f"http://{API_HOST}:{API_PORT}"
    
    # Check API health
    try:
        health_response = requests.get(f"{api_url}/health", timeout=5)
        if health_response.status_code != 200 or health_response.json().get("status") != "healthy":
            print(f"✗ API not healthy: {health_response.json()}")
            return
    except Exception as e:
        print(f"✗ Cannot reach API at {api_url}: {e}")
        print("  Start the API with: python -m src.api")
        return
    
    # Load distribution
    distribution = load_training_distribution()
    
    # Generate and send samples
    print(f"\n{'='*60}")
    print(f"Simulating {mode.upper()} traffic")
    print(f"{'='*60}")
    print(f"Sending {count} predictions...")
    
    success_count = 0
    for i in range(count):
        if mode == "normal":
            sample = generate_normal_sample(distribution)
        elif mode == "shifted":
            sample = generate_shifted_sample(distribution)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        success = send_prediction(sample, api_url)
        if success:
            success_count += 1
        
        if (i + 1) % 10 == 0:
            print(f"  Progress: {i + 1}/{count} sent ({success_count} successful)")
        
        time.sleep(delay)
    
    print(f"\n[OK] Completed: {success_count}/{count} predictions successful")
    
    if mode == "shifted":
        print("\n" + "="*60)
        print("SHIFTED TRAFFIC SENT")
        print("="*60)
        print("This simulated traffic has:")
        print("  • Longer distances (+50% mean)")
        print("  • Shorter delivery promises (-30% mean)")
        print("  • Changed category distribution (more electronics)")
        print("\nCheck monitoring endpoint for drift alerts:")
        print(f"  curl {api_url}/monitoring/summary")


def main():
    """Main simulator interface."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Simulate prediction traffic")
    parser.add_argument(
        "mode",
        choices=["normal", "shifted"],
        help="Traffic mode: 'normal' (from training distribution) or 'shifted' (deliberate drift)"
    )
    parser.add_argument(
        "--count",
        type=int,
        default=50,
        help="Number of predictions to send (default: 50)"
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.1,
        help="Delay between requests in seconds (default: 0.1)"
    )
    
    args = parser.parse_args()
    
    simulate_traffic(args.mode, args.count, args.delay)


if __name__ == "__main__":
    main()
