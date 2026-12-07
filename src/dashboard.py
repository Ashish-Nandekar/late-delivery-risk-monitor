"""
Streamlit dashboard for the Late Delivery Risk Predictor.

Provides visualization and interaction for predictions, feedback, and monitoring.
"""
import csv
import io
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# Streamlit executes this file as a script, sometimes with only src/ on sys.path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import API_HOST, API_PORT, FEATURES, MAX_BATCH_SIZE


# API base URL
API_URL = f"http://{API_HOST}:{API_PORT}"


def prediction_page():
    st.header("🔮 Make a Prediction")
    try:
        response = requests.get(f"{API_URL}/model", timeout=5)
        response.raise_for_status()
        model = response.json()
    except requests.HTTPError as exc:
        if exc.response.status_code == 404:
            st.error(f"The API at {API_URL} is missing /model. Restart the Late Delivery Risk API from this project.")
        elif exc.response.status_code == 503:
            st.error("The API is running but the model is unavailable. Check the API terminal for details.")
        else:
            st.error(f"The API at {API_URL} returned HTTP {exc.response.status_code} while loading the model.")
        return
    except (requests.RequestException, ValueError):
        st.error(f"Could not load the model from {API_URL}. Check the API terminal and API_PORT.")
        return

    metrics = model["metrics"]
    if metrics:
        st.caption(
            f"Historical Brazilian orders · {metrics['test_size']:,} held-out orders · "
            f"{metrics['precision']:.1%} of alerts were late · "
            f"{metrics['recall']:.1%} of late orders were flagged"
        )
    st.info("⚠️ **Demo Only** · The model estimates late-delivery probabilities from historical "
            "Brazilian orders. These estimates have not been calibrated.")
    if metrics and metrics["brier_score"] >= metrics["constant_brier_score"]:
        st.warning("On held-out orders, using the historical late-delivery rate gave a better probability estimate.")

    mode = st.radio("Order source", ["Example order", "Upload CSV", "Enter details"], horizontal=True)
    examples = model["examples"]
    features = None
    if mode == "Example order":
        if not examples:
            st.info("Retrain the model to load example orders, or enter an order manually.")
            return
        example = st.selectbox("Example order", list(examples))
        with st.expander("Order details"):
            st.dataframe(pd.DataFrame([examples[example]]), hide_index=True)
        if st.button("Predict example", type="primary"):
            features = examples[example]
    elif mode == "Upload CSV":
        batch_prediction_page(model)
        return
    else:
        features = manual_prediction_form(model)

    if features is not None:
        success, result = make_prediction(features)
        st.session_state.pop("latest_result", None)
        if success:
            st.session_state["latest_result"] = result
            st.session_state["latest_prediction_id"] = result["prediction_id"]
            st.session_state["last_order_features"] = features
        else:
            st.error(str(result.get("detail", result.get("error", "Prediction failed."))))

    result = st.session_state.get("latest_result")
    if result and result["model_version"] == model["model_version"]:
        estimate = f"Estimated probability of late delivery {result['probability']:.1%}"
        if result["prediction"] == "late_risk":
            st.error(f"⚠️ **Late Risk** · {estimate}")
        else:
            st.success(f"✅ **Low Risk** · {estimate}")
        with st.expander("📋 Prediction Details"):
            st.write(f"**Prediction ID** `{result['prediction_id']}`")
            st.write(f"**Model version** {result['model_version']}")
            st.write(f"**Timestamp** {result['timestamp']}")
            st.write(f"**Review threshold** {model['threshold']:.1%}")


def manual_prediction_form(model):
    categories = model["allowed_categories"]
    if any(not categories.get(feature) for feature in ("product_category", "customer_state")):
        st.error("The model has no category choices. Retrain it and restart the API.")
        return None
    defaults = st.session_state.get("last_order_features", model["examples"].get("Typical score", {}))
    with st.form("prediction_form"):
        st.subheader("Order Information")
        left, right = st.columns(2)
        with left:
            fields = {
                "distance_km": st.number_input("Distance (km)", 0.0, 10000.0,
                                              float(defaults.get("distance_km", 0)), step=1.0),
                "estimated_delivery_days": st.number_input("Promised delivery days", 0.0, 365.0,
                                                           float(defaults.get("estimated_delivery_days", 7))),
                "items_count": st.number_input("Items", 1, 100, int(defaults.get("items_count", 1))),
                "freight_value": st.number_input("Freight value (BRL)", 0.0, 10000.0,
                                                float(defaults.get("freight_value", 0))),
            }
        with right:
            for feature, label in [("product_category", "Product category"), ("customer_state", "Customer state")]:
                options = sorted(categories[feature])
                default = defaults.get(feature)
                fields[feature] = st.selectbox(label, options, index=options.index(default) if default in options else 0)
            weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            fields["order_weekday"] = st.selectbox(
                "Order weekday", list(range(7)), index=int(defaults.get("order_weekday", 0)),
                format_func=weekdays.__getitem__
            )
        if st.form_submit_button("🔮 Predict Delivery Risk", type="primary", use_container_width=True):
            return fields
    return None


def read_order_csv(content):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""), strict=True)
    required = set(FEATURES)
    headers = reader.fieldnames or []
    if len(headers) != len(set(headers)) or not required <= set(headers) <= required | {"order_id"}:
        raise ValueError("Use the template columns. The order_id column is optional.")

    orders, order_ids = [], []
    for row in reader:
        if len(orders) == MAX_BATCH_SIZE:
            raise ValueError(f"Upload up to {MAX_BATCH_SIZE} orders per file.")
        order_ids.append(row.get("order_id"))
        order = {field: value.strip() for field in FEATURES if (value := row[field]) is not None}
        if None in row:
            order["extra_csv_columns"] = row[None]
        orders.append(order)
    if not orders:
        raise ValueError("Add at least one order to the CSV.")
    return orders, order_ids


def batch_prediction_page(model):
    st.caption(f"Upload up to {MAX_BATCH_SIZE} orders. Use the model’s category and state codes.")
    example = model["examples"].get("Typical score")
    template = pd.DataFrame([example], columns=FEATURES) if example else pd.DataFrame(columns=FEATURES)
    st.download_button("Download CSV template", template.to_csv(index=False),
                       file_name="delivery_orders.csv", mime="text/csv")
    with st.expander("Supported category and state codes"):
        for field, label in [("product_category", "Product categories"), ("customer_state", "Customer states")]:
            st.write(label)
            st.caption(", ".join(sorted(model["allowed_categories"].get(field, []))))
    uploaded = st.file_uploader("Orders CSV", type=["csv"])
    if uploaded is None:
        return
    content = uploaded.getvalue()
    try:
        orders, order_ids = read_order_csv(content)
    except (UnicodeError, ValueError, csv.Error) as exc:
        st.error(f"Could not read the orders CSV. {exc}")
        return

    batch_key = (content, model["model_version"])
    if st.button(f"Predict {len(orders)} orders", type="primary"):
        st.session_state.pop("batch_results", None)
        try:
            response = requests.post(f"{API_URL}/predict/batch", json={"orders": orders}, timeout=45)
            response.raise_for_status()
            results = response.json()
        except (requests.RequestException, ValueError):
            st.error("The API could not complete the batch.")
            return
        rows = [
            {"row": item["row"], "order_id": order_ids[item["row"] - 1],
             **(item["result"] or {}), "error": item["error"]}
            for item in results
        ]
        st.session_state["batch_results"] = batch_key, rows

    saved_key, rows = st.session_state.get("batch_results", (None, []))
    if saved_key == batch_key:
        table = pd.DataFrame(rows).rename(columns={"probability": "risk_score"})
        failed = table["error"].notna().sum()
        st.write(f"{len(table) - failed} scored · {failed} failed")
        display_table = table.rename(columns={"risk_score": "Estimated late-delivery probability"})
        if "risk_score" in table:
            display_table["Estimated late-delivery probability"] = table["risk_score"].map("{:.1%}".format, na_action="ignore")
        st.dataframe(display_table, hide_index=True)
        for field in ("order_id", "error"):
            table[field] = table[field].map(
                lambda value: "'" + value if isinstance(value, str)
                and value.lstrip().startswith(("=", "+", "-", "@")) else value
            )
        st.download_button("Download prediction results", table.to_csv(index=False),
                           file_name="delivery_predictions.csv", mime="text/csv")


def check_api_health():
    """Check if API is running and healthy."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        response.raise_for_status()
        health = response.json()
        expected_fields = {"status", "model_version", "model_loaded", "database_accessible"}
        if isinstance(health, dict) and expected_fields <= health.keys():
            return True, health
        return False, {"error": f"{API_URL}/health did not return a Late Delivery Risk health response."}
    except (requests.RequestException, ValueError) as e:
        return False, {"error": str(e)}


def make_prediction(features: dict):
    """Make a prediction via API."""
    try:
        response = requests.post(f"{API_URL}/predict", json=features, timeout=10)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.json()
    except Exception as e:
        return False, {"error": str(e)}


def submit_feedback(prediction_id: str, late_delivery: bool):
    """Submit feedback via API."""
    try:
        response = requests.post(
            f"{API_URL}/feedback/{prediction_id}",
            json={"late_delivery": late_delivery},
            timeout=10
        )
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.json()
    except Exception as e:
        return False, {"error": str(e)}


def get_monitoring_summary():
    """Get monitoring summary from API."""
    try:
        response = requests.get(f"{API_URL}/monitoring/summary", timeout=10)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, response.json()
    except Exception as e:
        return False, {"error": str(e)}


def main():
    """Main dashboard interface."""
    st.set_page_config(
        page_title="Late Delivery Risk Predictor",
        page_icon="📦",
        layout="wide"
    )

    st.title("📦 Late Delivery Risk Predictor")
    st.markdown("**Portfolio Demo** - Estimates delivery risk at order placement time")

    # Check API health
    api_healthy, health_data = check_api_health()

    if not api_healthy:
        st.error("⚠️ **API Not Available**")
        st.write("Error:", health_data.get("error", "Unknown error"))
        st.info(f"Expected API at {API_URL}. Set the same API_PORT in both terminals.")
        return

    # Show API status
    with st.expander("ℹ️ API Status", expanded=False):
        if health_data.get("status") == "healthy":
            st.success(f"✓ API Healthy - Model: {health_data.get('model_version')}")
        else:
            st.warning(f"⚠ API Status: {health_data.get('status')}")
            if health_data.get("details"):
                st.write(health_data["details"])

    monitoring_tab, prediction_tab, feedback_tab = st.tabs(
        ["📊 Monitoring", "🔮 Make Prediction", "✅ Submit Feedback"]
    )
    with monitoring_tab:
        monitoring_page()
    with prediction_tab:
        prediction_page()
    with feedback_tab:
        feedback_page()

    st.divider()
    st.caption("**Portfolio Demo** · Late Delivery Risk Predictor · Public e-commerce data")


def monitoring_page():
    st.header("Monitoring Dashboard")

    # Refresh button
    if st.button("🔄 Refresh Data"):
        st.rerun()

    success, monitoring_data = get_monitoring_summary()

    if not success:
        st.error("Failed to load monitoring data")
        st.write(monitoring_data)
        return

    # Prediction Statistics
    st.subheader("📈 Prediction Statistics")
    pred_stats = monitoring_data.get("prediction_stats", {})

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Predictions", pred_stats.get("total_predictions", 0))
    with col2:
        late_count = pred_stats.get("late_risk_count", 0)
        late_pct = pred_stats.get("late_risk_percentage", 0) * 100
        st.metric("Late Risk", f"{late_count} ({late_pct:.1f}%)")
    with col3:
        low_count = pred_stats.get("low_risk_count", 0)
        low_pct = pred_stats.get("low_risk_percentage", 0) * 100
        st.metric("Low Risk", f"{low_count} ({low_pct:.1f}%)")

    # Input Quality
    st.subheader("🚫 Input Quality Issues")
    input_quality = monitoring_data.get("input_quality", {})
    rejection_counts = input_quality.get("rejection_counts", {})
    total_rejections = input_quality.get("total_rejections", 0)

    if total_rejections > 0:
        st.warning(f"**{total_rejections}** rejected requests")
        reject_df = pd.DataFrame([
            {"Issue Type": k.replace("_", " ").title(), "Count": v}
            for k, v in rejection_counts.items() if v > 0
        ])
        st.dataframe(reject_df, hide_index=True, use_container_width=True)
    else:
        st.success("✓ No input quality issues")

    # Prediction Shift
    st.subheader("📊 Prediction Shift Detection")
    pred_shift = monitoring_data.get("prediction_shift", {})
    status = pred_shift.get("status", "unknown")

    if status == "shift_detected":
        st.error("⚠️ **SHIFT DETECTED**")
        st.write(pred_shift.get("explanation", ""))

        col1, col2, col3 = st.columns(3)
        with col1:
            baseline = pred_shift.get("baseline_late_rate", 0) * 100
            st.metric("Validation alert rate", f"{baseline:.1f}%")
        with col2:
            recent = pred_shift.get("recent_late_rate", 0) * 100
            st.metric("Recent alert rate", f"{recent:.1f}%")
        with col3:
            diff = pred_shift.get("difference", 0) * 100
            st.metric("Difference", f"{diff:.1f}%", delta=f"{diff:.1f}%")

    elif status == "stable":
        st.success("✓ **STABLE** - No significant shift detected")
        st.write(pred_shift.get("explanation", ""))

    elif status == "insufficient_data":
        st.info("ℹ️ " + pred_shift.get("explanation", "No data available"))

    # Input Drift
    st.subheader("🔍 Input Drift Detection")
    input_drift = monitoring_data.get("input_drift", {})

    # Numeric features
    numeric_drift = input_drift.get("numeric_features", {})
    if numeric_drift:
        st.write("**Numeric Features (PSI)**")
        drift_data = []
        for feature, info in numeric_drift.items():
            status_icon = "⚠️" if info["status"] == "drift_detected" else "✓"
            drift_data.append({
                "Feature": feature.replace("_", " ").title(),
                "PSI": f"{info['psi']:.4f}",
                "Status": f"{status_icon} {info['status'].replace('_', ' ').title()}",
                "Sample Size": info["sample_size"]
            })

        drift_df = pd.DataFrame(drift_data)
        st.dataframe(drift_df, hide_index=True, use_container_width=True)

    # Categorical features
    categorical_drift = input_drift.get("categorical_features", {})
    if categorical_drift:
        st.write("**Categorical Features (Proportion Change)**")
        cat_data = []
        for feature, info in categorical_drift.items():
            status_icon = "⚠️" if info["status"] == "drift_detected" else "✓"
            cat_data.append({
                "Feature": feature.replace("_", " ").title(),
                "Max Drift": f"{info['max_drift']:.4f}",
                "Status": f"{status_icon} {info['status'].replace('_', ' ').title()}",
                "Sample Size": info["sample_size"]
            })

        cat_df = pd.DataFrame(cat_data)
        st.dataframe(cat_df, hide_index=True, use_container_width=True)

    if not numeric_drift and not categorical_drift:
        st.info(input_drift.get("message", "No drift data available."))

    # Performance Metrics
    st.subheader("✅ Performance Metrics (From Feedback)")
    perf = monitoring_data.get("performance_metrics", {})

    feedback_count = perf.get("feedback_count", 0)
    st.write(f"**Feedback Count:** {feedback_count}")

    if perf.get("message"):
        st.info("ℹ️ " + perf["message"])
    else:
        col1, col2 = st.columns(2)
        with col1:
            precision = perf.get("precision", 0)
            st.metric("Precision", f"{precision:.3f}")
            st.caption("Of predicted late, % actually late")
        with col2:
            recall = perf.get("recall", 0)
            st.metric("Recall", f"{recall:.3f}")
            st.caption("Of actually late, % we predicted")

        # Confusion matrix
        cm = perf.get("confusion_matrix", [[0, 0], [0, 0]])
        st.write("**Confusion Matrix:**")
        cm_df = pd.DataFrame(
            cm,
            columns=["Predicted: Low Risk", "Predicted: Late Risk"],
            index=["Actual: On-Time", "Actual: Late"]
        )
        st.dataframe(cm_df, use_container_width=True)



def feedback_page():
    st.header("✅ Submit Feedback")

    st.info("Submit the actual delivery outcome for a prediction to improve monitoring metrics.")

    with st.form("feedback_form"):
        prediction_id = st.text_input(
            "Prediction ID",
            value=st.session_state.get("latest_prediction_id", ""),
            placeholder="From the prediction result",
            help="UUID from the prediction response"
        )

        late_delivery = st.radio(
            "Delivery Outcome",
            options=[False, True],
            format_func=lambda x: "🕐 On-Time (Delivered by estimated date)" if not x else "⏰ Late (Delivered after estimated date)",
            help="Was the order delivered after the estimated delivery date?"
        )

        submitted = st.form_submit_button("✅ Submit Feedback", use_container_width=True)

        if submitted:
            if not prediction_id:
                st.error("Please enter a Prediction ID")
            else:
                success, result = submit_feedback(prediction_id, late_delivery)

                if success:
                    st.success("✓ Feedback Submitted Successfully")
                    st.write(f"Prediction ID: `{result.get('prediction_id')}`")
                    st.write(f"Recorded at: {result.get('timestamp')}")
                else:
                    st.error("❌ Feedback Submission Failed")
                    error_detail = result.get("detail", result.get("error", "Unknown error"))
                    st.write(error_detail)

                    if "not found" in str(error_detail).lower():
                        st.caption("💡 Make sure the Prediction ID is correct and exists.")
                    elif "already exists" in str(error_detail).lower():
                        st.caption("💡 Feedback has already been submitted for this prediction.")

if __name__ == "__main__":
    main()
