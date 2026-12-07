# Late Delivery Risk Predictor

**Portfolio demonstration** of an ML monitoring system that estimates delivery risk at order placement time, tracks predictions, accepts feedback, and monitors input drift and model performance.

[![Tests](https://github.com/YOUR_USERNAME/LateDeliveryRisk/actions/workflows/test.yml/badge.svg)](https://github.com/YOUR_USERNAME/LateDeliveryRisk/actions/workflows/test.yml)

## Purpose

This project demonstrates:
- End-to-end ML workflow (data prep → training → deployment → monitoring)
- FastAPI for ML serving with comprehensive input validation
- Drift detection (PSI for numeric, proportion comparison for categorical)
- Performance monitoring with feedback loop
- Streamlit dashboard for visualization
- Portfolio-quality code with tests, documentation, and CI/CD

**Demo User:** A shipping/operations analyst investigating potentially late orders early.

**Important:** This is a demonstration using public Brazilian e-commerce data (2016-2018). It is NOT a proven logistics product and should not be used with real customer data or for actual business decisions.

## Features

### 🔮 Prediction API
- Estimates delivery risk at order placement time
- Returns a late-risk label and an experimental model score (not a calibrated probability)
- Validates inputs against training data constraints
- Rejects forbidden post-delivery fields (leakage prevention)
- Tracks rejection counts by issue type

### ✅ Feedback Loop
- Record actual delivery outcomes (on-time vs late)
- Link feedback to predictions via UUID
- Prevents duplicate feedback (409 Conflict)
- Powers performance metrics

### 📊 Monitoring
- **Input Drift:** PSI for numeric features, proportion comparison for categorical
- **Prediction Shift:** Detects changes in late_risk rate vs baseline
- **Performance Metrics:** Precision, recall, confusion matrix from feedback
- **Input Quality:** Rejection counts by validation failure type

### 🎨 Dashboard
- One-click historical examples, CSV batches with row-level results, and manual entry with category dropdowns
- Feedback submission interface
- Real-time monitoring visualizations
- Drift alerts and explanations

### 🧪 Simulator
- Generate normal traffic (training distribution)
- Generate shifted traffic (deliberate drift for demo)
- Deterministic, reproducible demonstrations

## Architecture

```mermaid
graph LR
    A[Training Data] --> B[Data Prep]
    B --> C[Model Training]
    C --> D[Model Artifact + Metadata]
    D --> E[FastAPI]
    E --> F[SQLite DB]
    E --> G[Monitoring Module]
    F --> G
    G --> H[Streamlit Dashboard]
    E --> H
    I[Simulator] --> E
```

## Technology Stack

- **Data & ML:** pandas, scikit-learn, numpy, scipy
- **API:** FastAPI, uvicorn, pydantic
- **Storage:** SQLite
- **UI:** Streamlit
- **Testing:** pytest, httpx
- **CI/CD:** GitHub Actions

## Dataset

**Olist Brazilian E-Commerce Public Dataset**  
License: CC BY-NC-SA 4.0  
Source: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

~100k orders from 2016-2018 with delivery dates, geolocation, product categories, and freight values.

**Target:** `late_delivery = 1` if delivered after the promised calendar date. Delivery on the promised date counts as on time.

## Feature Engineering

All features use only information available at order placement:

- **distance_km:** Haversine distance from customer to seller (zip code geolocation)
- **estimated_delivery_days:** Days from purchase to promised delivery
- **items_count:** Number of items in order
- **freight_value:** Shipping cost
- **product_category:** Product category name
- **customer_state:** Customer's state (BR state code)
- **order_weekday:** Day of week (0=Monday, 6=Sunday)

**Leakage Prevention:** Forbidden columns (delivery dates, review scores, tracking events) are explicitly rejected by the API.

## Model

Training compares logistic regression, logistic regression with nonlinear spline features, and gradient boosting. Model selection uses validation average precision. The alert threshold maximizes F1 on the validation set. Fit and validation use outcomes observed before the next evaluation period.

On 12,457 later Olist orders from July and August 2018, the selected model caught 44.5% of late orders and 6.8% of alerts were correct. Average precision was 0.076 against a 0.048 late-order rate. Its Brier score of 0.0492 was worse than the constant historical-rate baseline at 0.0456. The report also evaluates plain logistic regression on the same orders. The dashboard displays the score as an experimental signal for reviewing orders.

**Artifact:** Complete pipeline saved with metadata including:
- Feature list and allowed categories
- Baseline statistics for drift detection
- Training date range and evaluation metrics

## Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd LateDeliveryRisk
```

### 2. Install Core Dependencies
```bash
pip install -r requirements.txt
```

Installs data science, API, and testing packages.

### 3. Install Dashboard (Optional, separate environment)
```bash
python -m venv .venv-dashboard
# Windows PowerShell:
.venv-dashboard\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv-dashboard/bin/activate
python -m pip install -r requirements-dashboard.txt
```

Run `python -m streamlit run src/dashboard.py` in this environment while the API runs in the core environment. The two frameworks require incompatible Starlette versions.

### 4. Download Data
1. Go to https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Download the dataset (requires Kaggle account)
3. Extract these files to `data/raw/`:
   - `olist_orders_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_products_dataset.csv`
   - `olist_customers_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `olist_geolocation_dataset.csv`

## Usage

### Data Preparation
```bash
python -m src.data_prep
```
Outputs:
- Class balance report
- Leakage check results
- `data/processed/training_data.csv`

### Model Training
```bash
python -m src.train
```
Outputs:
- Evaluation report with metrics
- `models/risk-v2.joblib` (trained pipeline)
- `models/risk-v2.json` (metadata)
- `reports/risk-v2_evaluation.json`

### Start API
```bash
python -m src.api
```
API available at `http://localhost:8000`

Endpoints:
- `GET /health` - API and model status
- `GET /model` - Model inputs, examples, and held-out metrics
- `POST /predict` - Score one order
- `POST /predict/batch` - Score an `orders` array with a result or error per row
- `POST /feedback/{prediction_id}` - Submit outcome
- `GET /monitoring/summary` - Monitoring dashboard data

### Start Dashboard
```bash
python -m streamlit run src/dashboard.py
```
Dashboard at `http://localhost:8501`

Choose **Example order** and click **Predict example** to score an order without typing. Under **Upload CSV**, download the template and upload up to 100 orders. The optional `order_id` column is carried into the results download. Use the category and state codes listed on the page.

### Run Simulator
```bash
# Normal traffic (training distribution)
python -m src.simulator normal --count 50

# Shifted traffic (triggers drift alerts)
python -m src.simulator shifted --count 50
```

## Example API Usage

### Make Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "distance_km": 350.5,
    "estimated_delivery_days": 7,
    "items_count": 2,
    "freight_value": 25.80,
    "product_category": "informatica_acessorios",
    "customer_state": "SP",
    "order_weekday": 1
  }'
```

Response:
```json
{
  "prediction_id": "550e8400-e29b-41d4-a716-446655440000",
  "prediction": "late_risk",
  "probability": 0.68,
  "model_version": "risk-v2",
  "timestamp": "2024-01-15T10:30:00.123456"
}
```

### Submit Feedback
```bash
curl -X POST http://localhost:8000/feedback/550e8400-e29b-41d4-a716-446655440000 \
  -H "Content-Type: application/json" \
  -d '{"late_delivery": true}'
```

### Get Monitoring Summary
```bash
curl http://localhost:8000/monitoring/summary | jq
```

## Drift Detection

### Numeric Features (PSI)
**Population Stability Index** compares distributions:
- Build bins from training quantiles, including tails
- Compare expected % (from baseline) vs actual % (recent)
- PSI = Σ (actual% - expected%) × ln(actual% / expected%)
- **Threshold:** PSI > 0.1 flags drift

**Example:**
- Baseline: distance = 250 ± 100 km
- Recent predictions: distance = 375 km (shifted)
- PSI > 0.1 → Drift detected

### Categorical Features
**Proportion Comparison:**
- Compare baseline proportions to recent
- Max drift = maximum absolute difference
- **Threshold:** >15% change flags drift

**Example:**
- Baseline: electronics=50%, books=30%, clothing=20%
- Recent: electronics=70%, books=15%, clothing=15%
- Max drift = 20% → Drift detected

### Prediction Shift
Compares the recent alert rate for the current model version with its validation alert rate. A difference over five percentage points triggers a shift alert.

**Interpretation:** Shift indicates input conditions changed (e.g., longer distances) or model behavior shifted. Does NOT mean model is wrong—means investigate what changed.

## Testing

```bash
# Run all tests
python -m pytest -v

# Run specific test module
python -m pytest tests/test_api.py -v

# Run with coverage
python -m pytest --cov=src --cov-report=html
```

The suite covers predictions, batch validation, feedback, monitoring, feature engineering, leakage, and model artifacts.

## CI/CD

GitHub Actions workflow (`.github/workflows/test.yml`):
- Installs core dependencies
- Runs pytest on every push/PR
- Creates deterministic synthetic data to smoke-test model artifact generation, then runs pytest
- Synthetic CI metrics do not represent real-world model quality

## Project Structure

```
LateDeliveryRisk/
├── .github/workflows/
│   └── test.yml              # CI workflow
├── data/
│   ├── raw/                  # Olist CSV files (user downloads)
│   ├── processed/            # training_data.csv
│   └── README.md             # Data documentation
├── docs/
│   ├── DECISIONS.md          # Design decisions
│   ├── STAGE_*.md            # Stage summaries
│   └── CI_FIXES.md           # CI compatibility notes
├── models/
│   ├── risk-v2.joblib    # Trained pipeline
│   └── risk-v2.json      # Metadata
├── reports/
│   └── risk-v2_evaluation.json
├── src/
│   ├── config.py             # Configuration
│   ├── data_prep.py          # Data loading and feature engineering
│   ├── train.py              # Model training
│   ├── database.py           # SQLite operations
│   ├── api.py                # FastAPI application
│   ├── monitoring.py         # Drift detection and metrics
│   ├── simulator.py          # Traffic generator
│   └── dashboard.py          # Streamlit UI
├── tests/
│   ├── test_data_prep.py     # Data tests
│   ├── test_model.py         # Model tests
│   └── test_api.py           # API and monitoring tests
├── requirements.txt          # Core dependencies
├── requirements-dashboard.txt # Streamlit (optional)
├── INSTALLATION.md           # Setup guide
└── README.md                 # This file
```

## Configuration

Edit `src/config.py` or set environment variables:

```python
API_HOST = "127.0.0.1"
API_PORT = 8000
MODEL_VERSION = "risk-v2"
PSI_THRESHOLD = 0.1
CATEGORICAL_DRIFT_THRESHOLD = 0.15
PREDICTION_SHIFT_THRESHOLD = 0.05
MIN_FEEDBACK_FOR_METRICS = 10
```

## Limitations & Future Work

### What This Does NOT Prove
- ❌ Does not prevent actual late deliveries
- ❌ Not validated on current logistics data
- ❌ Not production-ready (no auth, scaling, monitoring infra)
- ❌ Drift detection does not prove model failure
- ❌ Not tested with real customer data

### What Would Be Needed for Production
- Real order data from actual logistics operations
- Label delay handling (deliveries take days/weeks)
- Model calibration and threshold tuning
- Retraining policy and trigger conditions
- Access control and authentication
- Privacy review and PII handling
- Infrastructure (load balancing, caching, logging)
- Alerting and incident response
- A/B testing framework

### Improvements
- Add more sophisticated models (XGBoost, neural networks)
- Feature importance tracking
- Time-series analysis of drift
- Automated retraining pipeline
- More granular drift detection (per-state, per-category)
- Confidence intervals on metrics
- Explainability (SHAP, LIME)

## Interview Notes

**Key Design Decisions:**

1. **Why logistic regression?**  
   Interpretable, fast, transparent baseline. Good for portfolios because coefficients are explainable.

2. **Why not Evidently AI?**  
   This demonstrates understanding of drift detection from first principles. Evidently is great for production, but implementing PSI and categorical drift shows deeper knowledge.

3. **Does drift mean the model failed?**  
   No. Drift means input distribution changed. The model might still be correct—the world changed. Investigate root cause before retraining.

4. **Why track rejections separately?**  
   Rejections indicate data quality issues upstream. Don't store bad data, but count issues to identify systemic problems.

5. **Why SQLite?**  
   Simple, file-based, zero-config. Perfect for portfolio demos. Production would use PostgreSQL or similar.

6. **Why a separate dashboard environment?**
   The API pins Starlette for FastAPI, while current Streamlit releases require newer Starlette versions. Separate environments avoid the import conflict.

## License

This project uses the Olist Brazilian E-Commerce Public Dataset:
- **Dataset License:** CC BY-NC-SA 4.0
- **Project Code:** MIT License (see LICENSE file)

## Author

Built as a portfolio project demonstrating ML engineering, API design, monitoring, and testing best practices.

## Acknowledgments

- Olist for the public e-commerce dataset
- Brazilian e-commerce community for realistic delivery scenarios
- FastAPI, Streamlit, and scikit-learn communities
