# Stage 1 Summary: Data and Model

## What Was Built

### Project Structure
```
LateDeliveryRisk/
├── .github/workflows/
│   └── test.yml              # GitHub Actions CI workflow
├── data/
│   ├── raw/                  # (empty - awaiting user download)
│   ├── processed/            # (will contain training_data.csv)
│   └── README.md             # Data download instructions
├── docs/
│   ├── DECISIONS.md          # Design decisions log
│   └── STAGE_1_SUMMARY.md    # This file
├── models/                   # (will contain .joblib and .json)
├── reports/                  # (will contain evaluation .json)
├── src/
│   ├── __init__.py
│   ├── config.py             # Centralized configuration
│   ├── data_prep.py          # Data loading and feature engineering
│   └── train.py              # Model training and evaluation
├── tests/
│   ├── __init__.py
│   ├── test_data_prep.py     # Data preparation tests
│   └── test_model.py         # Model artifact tests
├── .gitignore
└── requirements.txt
```

### Core Modules

1. **config.py**: Centralized configuration with paths, thresholds, model version, and forbidden columns list

2. **data_prep.py**: 
   - Checks for required CSV files and provides clear download instructions
   - Loads and merges 6 Olist dataset tables
   - Computes Haversine distance between customer and seller using geolocation data
   - Engineers features known at order placement time
   - Creates binary target: `late_delivery = 1` if delivered after estimated date
   - Performs leakage check to ensure no post-delivery columns are present
   - Reports class balance
   - Saves processed data to `data/processed/training_data.csv`

3. **train.py**:
   - Loads processed data
   - Performs temporal split (before/after 2018-07-01)
   - Builds scikit-learn Pipeline with StandardScaler + OneHotEncoder + LogisticRegression
   - Uses `class_weight='balanced'` to handle class imbalance
   - Evaluates on test set: ROC-AUC, PR-AUC, precision, recall, confusion matrix
   - Compares to naive baseline (always predict low_risk)
   - Computes baseline statistics (mean/std for numeric, category proportions for categorical)
   - Saves model artifact (.joblib) and metadata (.json) with feature list, allowed categories, baseline stats, and evaluation metrics

### Tests

**test_data_prep.py** (7 tests, all passing):
- ✓ Haversine distance calculation correctness
- ✓ Distance from point to itself is zero
- ✓ Leakage check passes with valid features
- ✓ Leakage check fails when forbidden columns appear in features
- ✓ Leakage check fails when forbidden columns appear in data
- ✓ Class balance computation
- ✓ Forbidden columns list contains expected post-delivery fields

**test_model.py** (5 tests, all skipping correctly):
- Model artifact existence (skipped - not trained yet)
- Metadata existence (skipped - not trained yet)
- Metadata structure validation (skipped - not trained yet)
- No leakage in model features (skipped - not trained yet)
- Model performance better than baseline (skipped - not trained yet)

### GitHub Actions Workflow

`.github/workflows/test.yml` configured to:
- Run on push/PR to main/master
- Install dependencies
- Run all pytest tests

## Commands to Run (After Data Download)

### 1. Data Preparation
```bash
python -m src.data_prep
```
**Expected output:**
- Checks for required files
- Loads and merges 6 CSV files
- Reports number of orders, delivered orders, class balance
- Calculates distances with Haversine formula
- Runs leakage check
- Saves training_data.csv to data/processed/

### 2. Model Training
```bash
python -m src.train
```
**Expected output:**
- Loads processed data
- Performs temporal split
- Trains logistic regression pipeline
- Evaluates on test set
- Prints confusion matrix, ROC-AUC, precision, recall
- Compares to naive baseline
- Saves model and metadata to models/
- Saves evaluation report to reports/

### 3. Run Tests
```bash
python -m pytest -v
```

**Expected results after training:**
- 12 tests total (7 data prep + 5 model)
- All tests pass
- Model tests validate artifact structure and performance

## Current State

### ✓ Completed
- Project structure created
- Configuration module with centralized paths and thresholds
- Data preparation module with leakage prevention
- Training pipeline with proper evaluation
- Test suite for data preparation (7 tests passing)
- Test suite for model artifacts (5 tests, skipping correctly until trained)
- GitHub Actions workflow
- Design decisions documented
- Clear error messages when data is missing

### ⏸ Blocked
- **Data files not downloaded yet**
- Model training cannot proceed until data is available

### 📋 Next Steps (for user)
1. Download the Olist Brazilian E-Commerce dataset from Kaggle
2. Extract the 6 required CSV files to `data/raw/` (see `data/README.md` for exact filenames)
3. Run `python -m src.data_prep` to prepare the training data
4. Run `python -m src.train` to train the model
5. Run `python -m pytest -v` to verify all tests pass
6. Reply with "continue" to proceed to Stage 2 (API and persistence)

## Open Issues

**None** - Stage 1 is code-complete and tested. Waiting for data download to execute the full pipeline.

## Test Results

```
tests/test_data_prep.py::test_haversine_distance PASSED
tests/test_data_prep.py::test_haversine_distance_same_point PASSED
tests/test_data_prep.py::test_leakage_check_passes_with_valid_features PASSED
tests/test_data_prep.py::test_leakage_check_fails_with_forbidden_feature PASSED
tests/test_data_prep.py::test_leakage_check_fails_with_forbidden_data_column PASSED
tests/test_data_prep.py::test_get_class_balance PASSED
tests/test_data_prep.py::test_forbidden_columns_list PASSED

tests/test_model.py::test_model_artifact_exists SKIPPED (Model not trained yet)
tests/test_model.py::test_model_metadata_exists SKIPPED (Model not trained yet)
tests/test_model.py::test_model_metadata_structure SKIPPED (Model not trained yet)
tests/test_model.py::test_no_leakage_in_model_features SKIPPED (Model not trained yet)
tests/test_model.py::test_model_has_reasonable_performance SKIPPED (Model not trained yet)
```

**7 tests passed, 5 tests skipped (as expected)**
