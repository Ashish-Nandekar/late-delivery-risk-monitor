# Late Delivery Risk Predictor - Project Summary

## Overview

A complete, portfolio-quality machine learning monitoring system built in 4 stages. Estimates delivery risk at order placement, tracks predictions, monitors drift, and provides interactive visualization.

**Built for:** Portfolio demonstration and interview preparation  
**Completed:** December 2024  
**Tech Stack:** Python, FastAPI, Streamlit, scikit-learn, SQLite, pytest

---

## What Makes This Portfolio-Quality?

### 1. Complete ML Lifecycle
✅ Data preparation with leakage prevention  
✅ Model training with proper evaluation  
✅ Production API with validation  
✅ Monitoring with drift detection  
✅ Interactive dashboard  

### 2. Best Practices
✅ Comprehensive testing (30 tests)  
✅ CI/CD pipeline (GitHub Actions)  
✅ Documentation (README, design decisions, installation guide)  
✅ Configuration management (centralized, environment-aware)  
✅ Error handling and logging  

### 3. Real-World Considerations
✅ Drift detection (PSI, categorical proportions)  
✅ Performance monitoring (precision, recall, confusion matrix)  
✅ Input validation (types, ranges, categories)  
✅ Leakage prevention (forbidden post-delivery fields)  
✅ Feedback loop (ground truth collection)  

### 4. Interview-Ready
✅ Clear design decisions documented  
✅ Trade-offs explained (why X not Y?)  
✅ Limitations acknowledged  
✅ Production improvements outlined  

---

## Architecture

```
┌─────────────────┐
│  Training Data  │
│   (Olist CSV)   │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Data Prep     │ ← Feature engineering, leakage check
│  (data_prep.py) │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Model Training  │ ← Scikit-learn Pipeline + metadata
│   (train.py)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐    ┌──────────────┐
│ Model Artifact  │───▶│  FastAPI     │◀─── Simulator
│  .joblib + .json│    │   (api.py)   │
└─────────────────┘    └──────┬───────┘
                              │
                    ┌─────────┼─────────┐
                    ▼         ▼         ▼
              ┌─────────┐ ┌─────────┐ ┌──────────┐
              │ SQLite  │ │Monitoring│ │Dashboard │
              │   DB    │ │  Module │ │(Streamlit)│
              └─────────┘ └─────────┘ └──────────┘
```

---

## Key Features

### API (FastAPI)
**4 Endpoints:**
- `GET /health` - Model status
- `POST /predict` - Risk estimation
- `POST /feedback/{id}` - Ground truth submission
- `GET /monitoring/summary` - Complete monitoring data

**Validation:**
- Required fields, types, ranges
- Categories must be in training data
- Extra fields rejected (including post-delivery leakage)
- Rejection counts tracked by issue type

### Monitoring
**Drift Detection:**
- **PSI** for numeric features (distance, delivery days)
- **Proportion comparison** for categorical features
- **Prediction shift** detection (late_risk rate change)

**Performance Tracking:**
- Precision, recall, confusion matrix from feedback
- Handles insufficient feedback gracefully
- Minimum 10 feedback required for metrics

### Dashboard (Streamlit)
**3 Tabs:**
1. **Monitoring:** Drift alerts, performance metrics, input quality
2. **Prediction:** Interactive form with result display
3. **Feedback:** Submit actual outcomes

**Features:**
- Real-time data refresh
- Color-coded status indicators
- Clear demo warnings

### Simulator
**Traffic Generation:**
- **Normal mode:** Samples from training distribution
- **Shifted mode:** Deliberate drift (+50% distance, -30% delivery time)
- Deterministic, reproducible demonstrations

---

## Technical Highlights

### 1. Drift Detection Implementation

**PSI (Population Stability Index):**
```python
# Divide feature range into 10 bins (mean ± 3 std)
# Calculate expected % (from normal distribution)
# Calculate actual % (from recent predictions)
# PSI = Σ (actual% - expected%) × ln(actual% / expected%)
```

**Categorical Drift:**
```python
# Compare baseline proportions to recent
# Max drift = max absolute difference across categories
# Threshold: 15% flags drift
```

### 2. Leakage Prevention

**Compile-time enforcement:**
```python
FORBIDDEN_COLUMNS = [
    "order_delivered_customer_date",
    "review_score",
    # ... etc
]
```

**Runtime validation:**
- API rejects requests with forbidden fields
- Tests verify no leakage in model features

### 3. Feedback Loop

**Workflow:**
1. Prediction returns UUID
2. User submits feedback with UUID + outcome
3. Database links feedback to prediction
4. Metrics computed only from predictions with feedback
5. Duplicate feedback rejected (409 Conflict)

### 4. Temporal Validation

**Train/test split:**
- Orders before 2018-07-01 → training
- Orders after 2018-07-01 → testing
- Prevents data leakage from future to past

---

## Testing Strategy

### 30 Tests, 3 Modules

**test_data_prep.py (7 tests):**
- Haversine distance calculation
- Leakage detection (passes and fails)
- Class balance computation
- Forbidden columns validation

**test_model.py (5 tests):**
- Artifact existence and structure
- Metadata validation
- No leakage in features
- Performance > baseline

**test_api.py (18 tests):**
- Valid prediction (returned and persisted)
- Missing field, wrong type, out of range rejection
- Invalid category, unexpected field rejection
- Feedback submission (success, 404, 409)
- Health endpoint (with and without model)
- Monitoring endpoint structure
- Insufficient/sufficient feedback metrics
- Prediction shift detection
- PSI and categorical drift calculation
- One-class feedback handling

**CI/CD:**
- GitHub Actions runs 18 core tests (model tests skip)
- Installs dependencies without conflicts
- Passes on clean machine

---

## Project Statistics

**Code:**
- 8 source modules (~2,500 lines)
- 3 test modules (~800 lines)
- 30 tests (all passing)

**Documentation:**
- README.md (complete guide)
- INSTALLATION.md (setup instructions)
- DECISIONS.md (17 documented choices)
- 4 stage summaries
- API examples
- Drift calculation explanations

**Features:**
- 7 input features (leakage-free)
- 4 API endpoints
- 3 drift detection methods
- 2 traffic generation modes
- 1 interactive dashboard

---

## Interview Questions & Answers

### Q: Why logistic regression instead of XGBoost?

**A:** Transparent baseline. Coefficients are interpretable, training is fast, and it's a good starting point. For a portfolio, it shows I can build a complete system before optimizing model complexity. Production would A/B test more sophisticated models.

### Q: Why not use Evidently AI for drift detection?

**A:** Implementing PSI and categorical drift from first principles demonstrates understanding of the math. Evidently is great for production, but showing I can build it proves deeper knowledge. I'd use Evidently in production for the ecosystem and battle-testing.

### Q: Does drift mean the model is broken?

**A:** No. Drift means the input distribution changed—the world changed, not the model. The model might still be making correct predictions on the new distribution. Drift is a signal to investigate, not proof of failure. You'd want to:
1. Understand what changed (business process? seasonality?)
2. Check performance metrics (precision/recall from feedback)
3. Decide if retraining is needed

### Q: How would you deploy this to production?

**A:** 
1. **API:** Containerize with Docker, deploy to Kubernetes/ECS
2. **Database:** Migrate to PostgreSQL with proper indexing
3. **Monitoring:** Add Prometheus + Grafana for infrastructure metrics
4. **Authentication:** OAuth2 or API keys
5. **Scaling:** Load balancer, caching layer (Redis)
6. **Logging:** Centralized (ELK stack)
7. **CI/CD:** Automated testing, staging environment, blue-green deployment

### Q: What are the biggest limitations?

**A:**
1. **Data age:** 2016-2018 Brazilian e-commerce, may not generalize
2. **No authentication:** Anyone can use the API
3. **Single model:** No A/B testing or challenger models
4. **No retraining:** Manual process, not automated
5. **SQLite:** File-based, not suitable for high concurrency
6. **No explainability:** No SHAP or feature importance tracking

### Q: How would you improve this?

**A:** Priority order:
1. **Model comparison:** Add XGBoost, compare with logistic regression
2. **Explainability:** SHAP values for predictions
3. **Automated retraining:** Trigger on drift alerts + performance drop
4. **Time-series analysis:** Track drift over time, not just current state
5. **Per-segment monitoring:** Drift per state, per category
6. **Confidence intervals:** Uncertainty quantification on metrics

---

## Commands Reference

### Setup
```bash
pip install -r requirements.txt
pip install -r requirements-dashboard.txt  # Optional
```

### Data & Training
```bash
python -m src.data_prep
python -m src.train
```

### Testing
```bash
python -m pytest -v
python -m pytest --cov=src --cov-report=html
```

### Deployment
```bash
python -m src.api                          # Port 8000
streamlit run src/dashboard.py            # Port 8501
```

### Simulation
```bash
python -m src.simulator normal --count 50
python -m src.simulator shifted --count 50
```

### API Usage
```bash
curl http://localhost:8000/health
curl http://localhost:8000/monitoring/summary
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample.json
```

---

## Lessons Learned

### Technical
1. **Drift detection is subtle** - PSI calculation requires careful binning
2. **Pydantic V2 syntax changed** - `model_config` instead of `class Config`
3. **Dependency conflicts are real** - FastAPI/Streamlit starlette incompatibility
4. **Testing fixtures are powerful** - Temporary databases and mock models
5. **Configuration matters** - Centralized config makes testing much easier

### Process
1. **Build in stages** - Incremental delivery prevents overwhelm
2. **Test as you go** - Don't wait until the end
3. **Document decisions** - Future-you will thank you
4. **Clear error messages** - Save debugging time
5. **Portfolio ≠ production** - Acknowledge limitations

---

## Files Overview

### Source Code (src/)
- `config.py` - Configuration and constants
- `data_prep.py` - ETL and feature engineering
- `train.py` - Model training and evaluation
- `database.py` - SQLite operations
- `api.py` - FastAPI application
- `monitoring.py` - Drift detection and metrics
- `simulator.py` - Traffic generation
- `dashboard.py` - Streamlit UI

### Tests (tests/)
- `test_data_prep.py` - Data processing tests
- `test_model.py` - Model artifact tests
- `test_api.py` - API and monitoring tests

### Documentation (docs/)
- `DECISIONS.md` - Design choices
- `STAGE_1_SUMMARY.md` - Data and model
- `STAGE_2_SUMMARY.md` - API and persistence
- `STAGE_3_SUMMARY.md` - Monitoring
- `STAGE_4_SUMMARY.md` - Dashboard
- `CI_FIXES.md` - CI compatibility notes

### Root Files
- `README.md` - Complete project guide
- `INSTALLATION.md` - Setup instructions
- `PROJECT_SUMMARY.md` - This file
- `requirements.txt` - Core dependencies
- `requirements-dashboard.txt` - Dashboard dependencies
- `.gitignore` - Git exclusions
- `.github/workflows/test.yml` - CI/CD

---

## Timeline

**Stage 1 (Data & Model):** Data prep, training, evaluation, leakage checks  
**Stage 2 (API & Persistence):** FastAPI, SQLite, validation, feedback  
**Stage 3 (Monitoring):** Drift detection, performance metrics, simulator  
**Stage 4 (Dashboard):** Streamlit UI, visualization, interaction  

**Total:** ~2,500 lines of source code, 800 lines of tests, comprehensive documentation

---

## Conclusion

This project demonstrates:

✅ **End-to-end ML engineering** from data to deployment  
✅ **Production-ready practices** (testing, CI/CD, documentation)  
✅ **Monitoring expertise** (drift detection, performance tracking)  
✅ **API design** (FastAPI, validation, error handling)  
✅ **UI development** (Streamlit dashboard)  
✅ **Interview preparation** (documented decisions, trade-offs, improvements)  

**Result:** Portfolio piece that shows ability to build, deploy, and monitor ML systems in production-like environments.

---

**Repository:** https://github.com/YOUR_USERNAME/LateDeliveryRisk  
**Author:** Your Name  
**Date:** December 2024  
**License:** MIT (code), CC BY-NC-SA 4.0 (data)
