# Design Decisions

## Project: Late Delivery Risk Predictor

This document records design choices made during development.

---

### 1. Project Structure
**Decision:** Standard Python project layout with `src/` for modules, `tests/` for pytest, `data/` for datasets, `models/` for artifacts, `reports/` for evaluation output.

**Reason:** Clear separation of concerns, familiar to Python developers, easy to navigate during interviews.

---

### 2. Dataset
**Decision:** Olist Brazilian E-Commerce public dataset, downloaded manually by the user.

**Reason:** Real-world public data; demonstrates feature engineering on messy data; avoids synthetic data pitfalls.

---

### 3. Target Definition
**Decision:** `late_delivery = 1` if `order_delivered_customer_date > order_estimated_delivery_date`, else 0. Only include orders with status 'delivered'.

**Reason:** Clear, verifiable definition using timestamps in the dataset. Excludes canceled or in-transit orders to avoid label noise.

---

### 4. Leakage Prevention
**Decision:** Only features known at order placement time are allowed. A validation test checks that no post-delivery columns (delivery dates, review scores, tracking events) appear in feature names or API schema.

**Reason:** Critical for realistic evaluation. Leakage is a common interview topic.

---

### 5. Class Imbalance Handling
**Decision:** Use `class_weight='balanced'` in LogisticRegression to penalize errors on the minority class proportionally.

**Reason:** Transparent, interpretable, no need for resampling that complicates the pipeline.

---

### 6. Train/Test Split
**Decision:** Time-ordered split by `order_purchase_timestamp`. Orders before 2018-07-01 for training, after for testing.

**Reason:** Realistic evaluation; prevents data leakage from future to past; demonstrates understanding of temporal data.

---

### 7. Model Artifact
**Decision:** Save the entire scikit-learn Pipeline as one `.joblib` file with a companion `.json` metadata file (model version, feature list, training date range, baseline statistics).

**Reason:** Single artifact for deployment, reproducible, includes preprocessing; metadata supports drift detection.

---

### 8. Distance Calculation
**Decision:** Use geolocation data (lat/long by zip prefix) to compute Haversine distance in kilometers between customer and seller.

**Reason:** Approximation is documented; demonstrates basic geospatial feature engineering; known at order time.

---

### 9. Duplicate Feedback
**Decision:** Reject with 409 Conflict. The first feedback submission is the source of truth.

**Reason:** Prevents accidental overwrites; forces deliberate correction; logs the conflict.

---

### 10. Input Drift Method
**Decision:** PSI (Population Stability Index) for numeric features; category proportion comparison for categorical features. Thresholds: PSI > 0.1 flags drift; categorical proportion change > 15% flags drift.

**Reason:** Industry-standard metrics, explainable in interviews, deterministic.

---

### 11. Prediction Shift Detection
**Decision:** Compare the late_risk rate in the most recent N predictions (default 100) against the training baseline rate. Flag if difference > 0.05 (5 percentage points).

**Reason:** Simple ratio comparison, clear to business users, sensitive to meaningful shifts.

---

### 12. Insufficient Feedback Handling
**Decision:** Show "Insufficient feedback (n < 10)" message instead of precision/recall when fewer than 10 predictions have feedback or only one class is present.

**Reason:** Avoids misleading metrics with tiny samples; makes evaluation limitations explicit.

---

### 13. Configuration Management
**Decision:** Single `config.py` module with paths, thresholds, model version. All paths overridable via environment variables for tests.

**Reason:** Centralized, testable, easy to explain; no complex config libraries needed.

---

### 14. Rejected Request Logging
**Decision:** Count rejections by issue type (missing_field, wrong_type, invalid_category, out_of_range, unexpected_field). Do NOT store rejected request bodies or values.

**Reason:** Monitors data quality issues without accumulating bad data or sensitive information.

---

### 15. Monitoring Baseline
**Decision:** Store baseline statistics (mean, std for numeric; category counts for categorical) in model metadata during training. Use this as the reference distribution for drift detection.

**Reason:** Reproducible, versioned with the model, no need for separate baseline storage.

---

### 16. Dashboard Technology
**Decision:** Streamlit for the UI dashboard. Installed separately via `requirements-dashboard.txt` to avoid FastAPI/Streamlit dependency conflicts.

**Reason:** Streamlit is simple, requires minimal code, and perfect for portfolio demos. Installing separately avoids starlette version conflicts between FastAPI (<0.39) and Streamlit (>=0.40).

---

### 17. Sample Data Labeling
**Decision:** Dashboard clearly labels all sample data as "Demo Only" and warns against use with real customer information.

**Reason:** This is a portfolio demonstration, not a production tool. Clear warnings prevent misuse and set appropriate expectations.

---

