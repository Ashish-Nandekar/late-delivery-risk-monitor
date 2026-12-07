"""
Streamlit dashboard for the Late Delivery Risk Predictor.

Provides visualization and interaction for predictions, feedback, and monitoring.
"""
import streamlit as st
import requests
import pandas as pd
from datetime import datetime
import json

from src.config import API_HOST, API_PORT


# API base URL
API_URL = f"http://{API_HOST}:{API_PORT}"


def check_api_health():
    """Check if API is running and healthy."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        if response.status_code == 200:
            return True, response.json()
        else:
            return False, {"error": "API returned non-200 status"}
    except Exception as e:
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
        st.info("Start the API with: `python -m src.api`")
        return
    
    # Show API status
    with st.expander("ℹ️ API Status", expanded=False):
        if health_data.get("status") == "healthy":
            st.success(f"✓ API Healthy - Model: {health_data.get('model_version')}")
        else:
            st.warning(f"⚠ API Status: {health_data.get('status')}")
            if health_data.get("details"):
                st.write(health_data["details"])
    
    # Main tabs
    tab1, tab2, tab3 = st.tabs(["📊 Monitoring", "🔮 Make Prediction", "✅ Submit Feedback"])
    
    # Tab 1: Monitoring
    with tab1:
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
                st.metric("Baseline Late Rate", f"{baseline:.1f}%")
            with col2:
                recent = pred_shift.get("recent_late_rate", 0) * 100
                st.metric("Recent Late Rate", f"{recent:.1f}%")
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
            st.info("ℹ️ No drift data available. Make predictions to monitor drift.")
        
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
    
    # Tab 2: Make Prediction
    with tab2:
        st.header("🔮 Make a Prediction")
        
        st.info("⚠️ **Demo Only** - This form uses sample data for portfolio demonstration. "
                "Do not use with real customer or shipment information.")
        
        with st.form("prediction_form"):
            st.subheader("Order Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                distance_km = st.number_input(
                    "Distance (km)",
                    min_value=0.0,
                    max_value=5000.0,
                    value=350.5,
                    step=10.0,
                    help="Distance from customer to seller"
                )
                
                estimated_delivery_days = st.number_input(
                    "Estimated Delivery Days",
                    min_value=0.0,
                    max_value=60.0,
                    value=7.0,
                    step=0.5,
                    help="Days from purchase to promised delivery"
                )
                
                items_count = st.number_input(
                    "Items Count",
                    min_value=1,
                    max_value=50,
                    value=2,
                    step=1,
                    help="Number of items in order"
                )
                
                freight_value = st.number_input(
                    "Freight Value",
                    min_value=0.0,
                    max_value=500.0,
                    value=25.80,
                    step=1.0,
                    help="Shipping cost"
                )
            
            with col2:
                product_category = st.text_input(
                    "Product Category",
                    value="electronics",
                    help="e.g., electronics, books, clothing"
                )
                
                customer_state = st.text_input(
                    "Customer State",
                    value="SP",
                    max_chars=2,
                    help="Two-letter state code (e.g., SP, RJ, MG)"
                ).upper()
                
                order_weekday = st.selectbox(
                    "Order Weekday",
                    options=[0, 1, 2, 3, 4, 5, 6],
                    format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x],
                    help="Day of week the order was placed"
                )
            
            submitted = st.form_submit_button("🔮 Predict Delivery Risk", use_container_width=True)
            
            if submitted:
                features = {
                    "distance_km": distance_km,
                    "estimated_delivery_days": estimated_delivery_days,
                    "items_count": items_count,
                    "freight_value": freight_value,
                    "product_category": product_category,
                    "customer_state": customer_state,
                    "order_weekday": order_weekday
                }
                
                success, result = make_prediction(features)
                
                if success:
                    st.success("✓ Prediction Complete")
                    
                    prediction = result.get("prediction")
                    probability = result.get("probability", 0)
                    
                    # Show result with color
                    if prediction == "late_risk":
                        st.error(f"⚠️ **LATE RISK** (Probability: {probability:.1%})")
                        st.write("This order has elevated risk of late delivery.")
                    else:
                        st.success(f"✓ **LOW RISK** (Probability: {probability:.1%})")
                        st.write("This order is expected to arrive on time.")
                    
                    # Show details
                    with st.expander("📋 Prediction Details"):
                        st.write(f"**Prediction ID:** `{result.get('prediction_id')}`")
                        st.write(f"**Model Version:** {result.get('model_version')}")
                        st.write(f"**Timestamp:** {result.get('timestamp')}")
                        st.caption("Save the Prediction ID to submit feedback later.")
                else:
                    st.error("❌ Prediction Failed")
                    error_detail = result.get("detail", result.get("error", "Unknown error"))
                    st.write(error_detail)
    
    # Tab 3: Submit Feedback
    with tab3:
        st.header("✅ Submit Feedback")
        
        st.info("Submit the actual delivery outcome for a prediction to improve monitoring metrics.")
        
        with st.form("feedback_form"):
            prediction_id = st.text_input(
                "Prediction ID",
                placeholder="e.g., 550e8400-e29b-41d4-a716-446655440000",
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
    
    # Footer
    st.markdown("---")
    st.caption("**Portfolio Demo** - Late Delivery Risk Predictor | "
               "This is a demonstration project using public e-commerce data. "
               "Not for production use with real customer data.")


if __name__ == "__main__":
    main()
