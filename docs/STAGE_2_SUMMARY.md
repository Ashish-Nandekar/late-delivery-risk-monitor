# Stage 2 Summary: API and Persistence

## What Was Built

### New Modules

1. **src/database.py** (370 lines)
   - SQLite database schema with 3 tables: `predictions`, `feedback`, `rejections`
   - `init_database()` - Creates tables and initializes rejection counters
   - `save_prediction()` - Stores prediction with features (no PII)
   - `save_feedback()` - Records ground truth outcome, checks for duplicates
   - `increment_rejection()` - Counts rejected requests by issue type
   - `get_rejection_counts()` - Retrieves input quality metrics
   - `get_all_predictions()` - Fetches predictions with feedback status
   - `get_predictions_with_feedback()` - Only predictions with known outcomes
   - `get_recent_predictions()` - Latest N predictions for monitoring
   - `get_prediction_stats()` - Summary counts (total, by label, feedback count)

2. **src/api.py** (330 lines)
   - FastAPI application with 3 endpoints
   - Pydantic models with strict validation (extra fields forbidden)
   - Model loading from artifact with metadata
   - Input validation against training metadata (allowed categories)
   - Leakage prevention (rejects forbidden post-delivery fields)
   - Database persistence with graceful error handling

### API Endpoints

**GET /health**
- Returns: `status`, `model_version`, `model_loaded`, `database_accessible`, `details`
- Status: `healthy`, `degraded`, or `unhealthy`
- Helpful error messages when model or database unavailable

**POST /predict**
- Validates required fields, types, ranges, and categories
- Rejects extra/unexpected fields (including forbidden post-delivery columns)
- Returns: `prediction_id` (UUID), `prediction` (late_risk/low_risk), `probability`, `model_version`, `timestamp`
- Saves prediction and input features to database
- Returns 503 if model not loaded, 422 for invalid input

**POST /feedback/{prediction_id}**
- Accepts: `late_delivery` (boolean)
- Returns 404 if prediction_id not found
- Returns 409 (Conflict) if feedback already exists for this prediction
- Records timestamp of feedback submission

### Request Validation

Pydantic validates:
- **Required fields**: All 7 features must be present
- **Types**: float, int, str as specified
- **Ranges**: 
  - `distance_km`: 0-10,000 km
  - `estimated_delivery_days`: 0-365 days
  - `items_count`: 1-100
  - `freight_value`: 0-10,000
  - `order_weekday`: 0-6
  - `customer_state`: 2 characters
- **Categories**: Product category and state must be in training data
- **Extra fields**: Rejected (including forbidden columns like `review_score`)

Rejection counts tracked by type: `missing_field`, `wrong_type`, `invalid_category`, `out_of_range`, `unexpected_field`

### Database Schema

**predictions**
```sql
prediction_id TEXT PRIMARY KEY
timestamp TEXT
model_version TEXT
prediction TEXT  -- "late_risk" or "low_risk"
probability REAL
distance_km REAL
estimated_delivery_days REAL
items_count INTEGER
freight_value REAL
product_category TEXT
customer_state TEXT
order_weekday INTEGER
```

**feedback**
```sql
prediction_id TEXT PRIMARY KEY (FK to predictions)
timestamp TEXT
late_delivery INTEGER  -- 0 or 1
```

**rejections**
```sql
issue_type TEXT PRIMARY KEY
count INTEGER
```

No sensitive data (names, addresses, phone numbers) is stored.

### Configuration

All paths overridable via environment variables for testing:
- `DATA_DIR`, `MODELS_DIR`, `REPORTS_DIR`, `DB_PATH`
- `API_HOST`, `API_PORT`

### Tests

**tests/test_api.py** (11 tests, all passing):

1. ✓ **test_valid_prediction** - Valid request returns prediction and persists to database
2. ✓ **test_missing_field** - Missing required field rejected with 422
3. ✓ **test_wrong_type** - Wrong type (string instead of float) rejected with 422
4. ✓ **test_invalid_category** - Category not in training data rejected with 422
5. ✓ **test_out_of_range** - Negative distance rejected with 422
6. ✓ **test_unexpected_field** - Extra field (review_score) rejected with 422
7. ✓ **test_valid_feedback** - Feedback recorded and feedback_count increments
8. ✓ **test_feedback_unknown_id** - Unknown prediction_id returns 404
9. ✓ **test_duplicate_feedback** - Duplicate feedback rejected with 409 Conflict
10. ✓ **test_health_endpoint** - Returns healthy status when model loaded
11. ✓ **test_health_endpoint_no_model** - Returns degraded status with helpful message

All tests use temporary databases and mock models for isolation.

## Commands Run

1. Created database and API modules
2. Created comprehensive test suite
3. Ran all tests: `python -m pytest -v`

## Test Results

**✓ 18 tests passed, 5 tests skipped (model tests, as expected)**

```
tests/test_api.py::test_valid_prediction PASSED
tests/test_api.py::test_missing_field PASSED
tests/test_api.py::test_wrong_type PASSED
tests/test_api.py::test_invalid_category PASSED
tests/test_api.py::test_out_of_range PASSED
tests/test_api.py::test_unexpected_field PASSED
tests/test_api.py::test_valid_feedback PASSED
tests/test_api.py::test_feedback_unknown_id PASSED
tests/test_api.py::test_duplicate_feedback PASSED
tests/test_api.py::test_health_endpoint PASSED
tests/test_api.py::test_health_endpoint_no_model PASSED

tests/test_data_prep.py::* (7 tests) PASSED
tests/test_model.py::* (5 tests) SKIPPED - Model not trained yet
```

## How to Use (After Training Model)

### 1. Start the API
```bash
python -m src.api
```
Starts on `http://127.0.0.1:8000`

### 2. Check Health
```bash
curl http://localhost:8000/health
```
Expected response:
```json
{
  "status": "healthy",
  "model_version": "baseline-v1",
  "model_loaded": true,
  "database_accessible": true,
  "details": null
}
```

### 3. Make a Prediction
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "distance_km": 350.5,
    "estimated_delivery_days": 7,
    "items_count": 2,
    "freight_value": 25.80,
    "product_category": "electronics",
    "customer_state": "SP",
    "order_weekday": 1
  }'
```
Expected response:
```json
{
  "prediction_id": "550e8400-e29b-41d4-a716-446655440000",
  "prediction": "late_risk",
  "probability": 0.68,
  "model_version": "baseline-v1",
  "timestamp": "2024-01-15T10:30:00.123456"
}
```

### 4. Submit Feedback
```bash
curl -X POST http://localhost:8000/feedback/550e8400-e29b-41d4-a716-446655440000 \
  -H "Content-Type: application/json" \
  -d '{"late_delivery": true}'
```
Expected response:
```json
{
  "message": "Feedback recorded successfully",
  "prediction_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2024-01-15T14:00:00.123456"
}
```

## Design Decisions Documented

Updated `docs/DECISIONS.md` with:
- **Decision 9**: Duplicate feedback rejected with 409 Conflict
- **Decision 14**: Rejection counts tracked by issue type, no bad data stored

## Installation Note

**Two-stage installation** to avoid FastAPI/Streamlit dependency conflicts:

```bash
# 1. Install core packages (data prep, training, API, testing)
pip install -r requirements.txt

# 2. Install dashboard (optional, for Stage 4)
pip install -r requirements-dashboard.txt
```

CI/CD only installs `requirements.txt`, which is sufficient for all tests.

## Open Issues

**None** - Stage 2 is complete and all tests pass.

## What's Next

Stage 3 will add:
- **GET /monitoring/summary** endpoint
- Prediction shift detection (recent predictions vs baseline)
- Input drift detection (PSI for numeric, proportion comparison for categorical)
- Performance metrics from feedback (precision, recall, confusion matrix)
- Handling of insufficient feedback and single-class scenarios
- Deterministic simulator for demonstrating drift detection

## Current State

**✓ Completed:**
- Database persistence with 3 tables
- FastAPI with health, predict, and feedback endpoints
- Comprehensive input validation (types, ranges, categories, extra fields)
- Leakage prevention (forbidden post-delivery columns rejected)
- Duplicate feedback handling with 409 Conflict
- Rejection counting by issue type
- 11 API tests covering all validation scenarios
- Configuration overridable for testing

**Files Added (3):**
- `src/database.py`
- `src/api.py`
- `tests/test_api.py`

**Total Project Status:**
- 23 tests total: 18 passing, 5 skipped (waiting for model training)
- 6 source modules, 3 test modules
- Ready for Stage 3: Monitoring
