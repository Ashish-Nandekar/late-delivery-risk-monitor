# Stage 3 Summary: Monitoring

## What Was Built

### New Modules

1. **src/monitoring.py** (450 lines)
   - `load_baseline_statistics()` - Loads training statistics from model metadata
   - `calculate_psi()` - Population Stability Index for numeric features
   - `calculate_categorical_drift()` - Proportion comparison for categorical features
   - `detect_input_drift()` - Checks all monitored features against baseline
   - `detect_prediction_shift()` - Compares recent late_risk rate to baseline
   - `calculate_performance_metrics()` - Precision, recall, confusion matrix from feedback
   - `get_monitoring_summary()` - Complete monitoring report

2. **src/simulator.py** (230 lines)
   - `generate_normal_sample()` - Sample from training distribution
   - `generate_shifted_sample()` - Deliberately modified to trigger drift
   - `simulate_traffic()` - Send N predictions to API
   - Command-line interface for demonstrating monitoring

### New API Endpoint

**GET /monitoring/summary**

Returns comprehensive monitoring data:
```json
{
  "prediction_stats": {
    "total_predictions": int,
    "late_risk_count": int,
    "late_risk_percentage": float,
    "low_risk_count": int,
    "low_risk_percentage": float
  },
  "input_quality": {
    "rejection_counts": {
      "missing_field": int,
      "wrong_type": int,
      "invalid_category": int,
      "out_of_range": int,
      "unexpected_field": int
    },
    "total_rejections": int
  },
  "prediction_shift": {
    "baseline_late_rate": float,
    "recent_late_rate": float,
    "difference": float,
    "threshold": float,
    "status": "stable" | "shift_detected" | "insufficient_data",
    "sample_size": int,
    "explanation": str
  },
  "input_drift": {
    "numeric_features": {
      "distance_km": {
        "psi": float,
        "status": "stable" | "drift_detected",
        "sample_size": int
      },
      "estimated_delivery_days": {...}
    },
    "categorical_features": {
      "product_category": {
        "max_drift": float,
        "status": "stable" | "drift_detected",
        "sample_size": int
      },
      "customer_state": {...}
    }
  },
  "performance_metrics": {
    "feedback_count": int,
    "precision": float | null,
    "recall": float | null,
    "confusion_matrix": [[int, int], [int, int]] | null,
    "message": str | null
  }
}
```

## Drift Detection Methods

### Input Drift - Numeric Features (PSI)

**Population Stability Index** compares current distribution to baseline:
1. Divide feature range into 10 bins (baseline mean ± 3 std)
2. Calculate expected % in each bin (from normal distribution)
3. Calculate actual % in each bin (from recent predictions)
4. PSI = Σ (actual% - expected%) × ln(actual% / expected%)

**Thresholds:**
- PSI < 0.1: Stable
- PSI ≥ 0.1: Drift detected

**Example:**
- Baseline: distance_km mean=250, std=100
- Recent predictions: mean=375 (shifted)
- PSI > 0.1 → Drift alert

### Input Drift - Categorical Features

**Proportion Comparison** checks category distribution changes:
1. Calculate baseline proportions (from training)
2. Calculate current proportions (from recent predictions)
3. Max drift = maximum absolute difference across all categories

**Thresholds:**
- Max drift < 15%: Stable
- Max drift ≥ 15%: Drift detected

**Example:**
- Baseline: electronics=50%, books=30%, clothing=20%
- Recent: electronics=70%, books=15%, clothing=15%
- Max drift = |0.70 - 0.50| = 0.20 (20%) → Drift alert

### Prediction Shift

**Late Risk Rate Comparison:**
1. Calculate baseline late_risk rate (from training: ~baseline_late_rate)
2. Calculate recent late_risk rate (last 100 predictions)
3. Difference = |recent_rate - baseline_rate|

**Thresholds:**
- Difference < 5%: Stable
- Difference ≥ 5%: Shift detected

**Explanation:** Shift indicates input conditions may have changed (e.g., longer distances, shorter promises), or model behavior has shifted. This does NOT mean the model is wrong - it means you should investigate what changed.

## Performance Metrics

Calculated only from predictions with feedback:

- **Precision:** Of predictions labeled "late_risk", how many were actually late?
- **Recall:** Of actual late deliveries, how many did we predict?
- **Confusion Matrix:** [[TN, FP], [FN, TP]]

**Minimum Requirements:**
- At least 10 predictions with feedback
- Both outcome classes present (late and on-time)

**Insufficient Feedback Messages:**
- "Insufficient feedback (n < 10)" - Need more feedback
- "Only one class present" - Need examples of both outcomes

## Simulator Usage

### Normal Traffic (Baseline Distribution)
```bash
python -m src.simulator normal --count 50
```
Generates predictions from training distribution. Should NOT trigger drift alerts.

### Shifted Traffic (Demonstrate Drift)
```bash
python -m src.simulator shifted --count 50
```
Generates predictions with:
- **+50% longer distances**
- **-30% shorter delivery promises**
- **Changed category distribution** (more electronics)

Should trigger:
- ✓ Input drift alerts (PSI and categorical)
- ✓ Prediction shift alert (higher late_risk rate)

## Configuration (config.py)

```python
PSI_THRESHOLD = 0.1                    # PSI > 0.1 flags numeric drift
CATEGORICAL_DRIFT_THRESHOLD = 0.15     # 15% proportion change flags categorical drift
PREDICTION_SHIFT_THRESHOLD = 0.05      # 5 percentage point difference flags shift
PREDICTION_SHIFT_WINDOW = 100          # Most recent N predictions for shift detection
MIN_FEEDBACK_FOR_METRICS = 10          # Minimum feedback to compute precision/recall
```

## Tests

**7 new tests (all passing):**

12. ✓ **test_monitoring_endpoint** - Endpoint returns complete summary structure
13. ✓ **test_insufficient_feedback_metrics** - Shows message when feedback < 10
14. ✓ **test_performance_metrics_with_feedback** - Computes metrics with ≥10 feedback
15. ✓ **test_prediction_shift_detection** - Detects when late_risk rate changes
16. ✓ **test_psi_calculation** - PSI correctly identifies distribution shifts
17. ✓ **test_categorical_drift_detection** - Detects category proportion changes
18. ✓ **test_one_class_feedback** - Handles all-same-class feedback gracefully

**Total: 30 tests passing**
- 18 API tests (11 original + 7 monitoring)
- 7 data prep tests
- 5 model artifact tests

## Example Workflow

### 1. Start API
```bash
python -m src.api
```

### 2. Send Normal Traffic
```bash
python -m src.simulator normal --count 50
```

### 3. Check Monitoring (Before Drift)
```bash
curl http://localhost:8000/monitoring/summary | jq '.input_drift'
```
Expected: All features show `"status": "stable"`

### 4. Send Shifted Traffic
```bash
python -m src.simulator shifted --count 50
```

### 5. Check Monitoring (After Drift)
```bash
curl http://localhost:8000/monitoring/summary
```
Expected:
- `input_drift.numeric_features.distance_km.status`: `"drift_detected"`
- `input_drift.numeric_features.estimated_delivery_days.status`: `"drift_detected"`
- `prediction_shift.status`: `"shift_detected"`
- `prediction_shift.explanation`: Describes the shift with numbers

### 6. Submit Feedback
```bash
# Get prediction IDs from database or API responses
curl -X POST http://localhost:8000/feedback/{prediction_id} \
  -H "Content-Type: application/json" \
  -d '{"late_delivery": true}'
```

### 7. Check Performance Metrics
```bash
curl http://localhost:8000/monitoring/summary | jq '.performance_metrics'
```
After ≥10 feedback submissions, shows precision, recall, confusion matrix.

## Commands Run

1. Created monitoring.py and simulator.py modules
2. Updated requirements.txt (added scipy, requests)
3. Added /monitoring/summary endpoint to API
4. Created 7 comprehensive monitoring tests
5. Ran full test suite: `python -m pytest -v`

## Test Results

**✓ 30 tests passed**

```
tests/test_api.py::* (18 tests) PASSED
tests/test_data_prep.py::* (7 tests) PASSED
tests/test_model.py::* (5 tests) PASSED
```

All monitoring tests pass:
- Endpoint returns complete summary
- Insufficient feedback handled gracefully
- Metrics calculated with sufficient feedback
- Prediction shift detected correctly
- PSI calculation works
- Categorical drift detected
- One-class feedback handled

## What This Enables

**For Operations Teams:**
- Monitor input quality (rejections by type)
- Track prediction distribution (late_risk vs low_risk)
- Detect when inputs differ from training (drift)
- Detect when predictions shift (potential issue or changed conditions)
- Measure real-world performance (precision/recall from feedback)

**For ML Engineers:**
- Identify when to retrain (drift alerts)
- Debug production issues (what changed?)
- Validate model behavior (prediction shift)
- Track ground truth performance (feedback metrics)

**What It Does NOT Do:**
- Does NOT automatically retrain the model
- Does NOT prove deliveries are actually late (only predictions)
- Does NOT guarantee model is "correct" or "broken"
- Provides signals to investigate, not automated decisions

## Open Issues

**None** - Stage 3 is complete and all 30 tests pass.

## Next Steps

Stage 4 will add:
- Streamlit dashboard for visualization
- Interactive forms for predictions and feedback
- Charts for drift detection
- Recent predictions table
- Clear labeling of sample/simulated data

**Files Added (2):**
- `src/monitoring.py`
- `src/simulator.py`

**Files Modified (3):**
- `src/api.py` - Added /monitoring/summary endpoint
- `requirements.txt` - Added scipy, requests
- `tests/test_api.py` - Added 7 monitoring tests

**Total Project Status:**
- 30 tests: all passing
- 4 API endpoints: /health, /predict, /feedback, /monitoring/summary
- 8 source modules, 3 test modules
- Ready for Stage 4: Dashboard
