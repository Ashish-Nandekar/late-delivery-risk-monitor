# CI/CD Compatibility Fixes

## Issues Fixed

### 1. Pandas SettingWithCopyWarning AttributeError

**Problem:** GitHub Actions failed during pytest collection with:
```
src/data_prep.py:17: AttributeError: module 'pandas.errors' has no attribute 'SettingWithCopyWarning'
```

**Root Cause:** The `SettingWithCopyWarning` attribute was removed in pandas 2.2+. The CI environment installs the latest pandas by default.

**Solution:** 
- Removed the `warnings.filterwarnings('ignore', category=pd.errors.SettingWithCopyWarning)` line from `src/data_prep.py`
- The warning was being suppressed unnecessarily; the code already uses `.copy()` properly where needed

**Files Changed:**
- `src/data_prep.py` - Removed lines 12-13 (import warnings and filterwarnings call)

### 2. FastAPI/Streamlit Dependency Conflict

**Problem:** 
```
ERROR: Cannot install fastapi 0.115.0 and streamlit 1.59.2
  fastapi 0.115.0 depends on starlette<0.39.0 and >=0.37.2
  streamlit 1.59.2 depends on starlette>=0.40.0
```

**Root Cause:** FastAPI and Streamlit have conflicting starlette version requirements.

**Solution:** Split requirements into two files:

1. **`requirements.txt`** - Core packages (data prep, training, API, testing)
   - Pinned versions for ML packages (numpy, pandas, scikit-learn)
   - Compatible version ranges for FastAPI ecosystem
   - No streamlit

2. **`requirements-dashboard.txt`** - Optional dashboard packages
   - Streamlit for the UI (Stage 4 only)
   - Installed separately: `pip install -r requirements-dashboard.txt`

**Files Changed:**
- `requirements.txt` - Core packages only, compatible version ranges
- `requirements-dashboard.txt` - NEW file for dashboard dependencies

## Installation

### For Development (All Stages)
```bash
# Install core packages
pip install -r requirements.txt

# After Stage 4, install dashboard (optional)
pip install -r requirements-dashboard.txt
```

### For CI/CD (Automated Testing)
```bash
# Only install core packages (CI workflow already configured)
pip install -r requirements.txt
pytest -v
```

### For Production API (No Dashboard)
```bash
# Only install core packages
pip install -r requirements.txt
python -m src.api
```

## Package Versions

### Core (requirements.txt)
```
numpy==2.2.6
pandas==2.2.3
scikit-learn==1.6.1
joblib==1.4.2
fastapi>=0.115.0,<0.116.0
uvicorn>=0.30.0
pydantic>=2.13.0,<3.0.0
starlette>=0.37.2,<0.41.0
pytest==8.3.3
httpx>=0.28.0
```

### Dashboard (requirements-dashboard.txt)
```
streamlit>=1.28.0
```

## Test Results

### Core Tests (Without Dashboard)
```
18 passed, 14 warnings in 3.32s
```

All core functionality tests pass:
- 11 API tests (PASSED)
- 7 data preparation tests (PASSED)

### With Trained Model
```
23 passed, 14 warnings in 3.31s
```
- 11 API tests (PASSED)
- 7 data prep tests (PASSED)
- 5 model tests (PASSED)

## CI/CD Compatibility

### GitHub Actions Workflow
The existing workflow (`.github/workflows/test.yml`) will now:
1. ✅ Install core dependencies without conflicts
2. ✅ Collect tests without AttributeError
3. ✅ Run 18 tests that don't require Streamlit
4. ⊘ Skip 5 model artifact tests (expected - model not trained in CI)

### Expected CI Output
```
✓ Install dependencies (no conflicts)
✓ Collect 23 tests
✓ Run 18 tests (PASS)
⊘ Skip 5 tests (model not trained)
```

## Why This Approach?

1. **CI Speed** - CI doesn't need Streamlit, so we don't install it
2. **Conflict Avoidance** - FastAPI and Streamlit have incompatible starlette requirements
3. **Modularity** - Dashboard is optional; API and training work independently
4. **Production Ready** - API deployments don't need UI dependencies

## Verification Commands

```bash
# Test core functionality (CI simulation)
pip install -r requirements.txt
python -m pytest tests/test_api.py tests/test_data_prep.py -v

# Test with dashboard (local development, Stage 4)
pip install -r requirements-dashboard.txt
# (dashboard tests will be added in Stage 4)

# Check package versions
pip list | grep -E "fastapi|streamlit|starlette"
```

## Summary

✅ **Fixed:** pandas AttributeError in CI  
✅ **Fixed:** FastAPI/Streamlit dependency conflict  
✅ **Verified:** Tests pass with core requirements only  
✅ **Verified:** No SettingWithCopyWarning appears  
✅ **Added:** Separate requirements file for dashboard  

**Status:** Ready for CI/CD deployment
