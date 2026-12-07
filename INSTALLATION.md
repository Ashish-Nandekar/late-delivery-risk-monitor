# Installation Guide

## Quick Start

### 1. Clone and Setup
```bash
git clone <repository-url>
cd LateDeliveryRisk
```

### 2. Install Core Dependencies
```bash
pip install -r requirements.txt
```

This installs:
- Data science packages (numpy, pandas, scikit-learn)
- API framework (FastAPI, uvicorn)
- Testing tools (pytest, httpx)

### 3. Download Data
1. Go to https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Download the dataset
3. Extract these files to `data/raw/`:
   - `olist_orders_dataset.csv`
   - `olist_order_items_dataset.csv`
   - `olist_products_dataset.csv`
   - `olist_customers_dataset.csv`
   - `olist_sellers_dataset.csv`
   - `olist_geolocation_dataset.csv`

### 4. Prepare Data and Train Model
```bash
# Prepare training data
python -m src.data_prep

# Train model
python -m src.train

# Run tests
python -m pytest -v
```

### 5. Start API
```bash
python -m src.api
```

API available at: http://localhost:8000

## Optional: Dashboard (Stage 4)

The dashboard needs its own virtual environment. The core environment pins Starlette for FastAPI, while current Streamlit releases need a newer Starlette version.

```bash
python -m venv .venv-dashboard
# Windows PowerShell:
.venv-dashboard\Scripts\Activate.ps1
# macOS/Linux instead:
# source .venv-dashboard/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dashboard.txt
python -m streamlit run src/dashboard.py
```

Keep the API running in the core environment (`python -m src.api`) while the dashboard runs in this environment.

On Windows, you can start the dashboard without activating its environment.

```powershell
.\.venv-dashboard\Scripts\python.exe -m streamlit run src/dashboard.py
```

## For CI/CD

GitHub Actions automatically:
1. Installs core dependencies from `requirements.txt`
2. Generates deterministic synthetic data and trains a smoke-test artifact
3. Runs pytest against the application and artifact

The synthetic CI dataset only checks that training and artifact loading work. It does not validate real delivery prediction quality.

The workflow file is at `.github/workflows/test.yml`

## Troubleshooting

### Dependency Conflicts

If Streamlit fails to import `DEFAULT_EXCLUDED_CONTENT_TYPES` from Starlette, it is running in the core environment with an older Starlette version. Create and activate the separate dashboard environment above, then install `requirements-dashboard.txt` there.

If you need to recreate the core environment:
```bash
pip install -r requirements.txt
```

### Missing Data Files

If `python -m src.data_prep` fails:
```
❌ MISSING DATA FILES
📥 Download Instructions:
1. Go to: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Download the dataset
3. Extract files to: data/raw/
```

### Model Not Found

If `python -m src.api` shows "Model not loaded":
```bash
python -m src.data_prep
python -m src.train
```

The API will start but return 503 errors until the model is trained.

## Package Versions

### Core (requirements.txt)
- numpy==2.2.6
- pandas==2.2.3
- scikit-learn==1.6.1
- fastapi>=0.115.0,<0.116.0
- uvicorn>=0.30.0
- pydantic>=2.13.0,<3.0.0
- pytest==8.3.3
- httpx>=0.28.0
- joblib==1.4.2

### Dashboard (requirements-dashboard.txt)
- streamlit>=1.28.0

## Verification

```bash
# Check installations
python -c "import numpy, pandas, sklearn, fastapi; print('✓ Core packages OK')"

# Run tests
python -m pytest -v

# Check API health
curl http://localhost:8000/health
```

## Development Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download data (manual)
# See step 3 in Quick Start

# 3. Prepare and train
python -m src.data_prep
python -m src.train

# 4. Run tests
python -m pytest -v

# 5. Start API
python -m src.api

# 6. (Optional) Install dashboard
pip install -r requirements-dashboard.txt
```

## Production Deployment

For API-only deployment (no dashboard):
```bash
pip install -r requirements.txt
python -m src.api
```

Environment variables:
- `API_HOST` (default: 127.0.0.1)
- `API_PORT` (default: 8000)
- `DB_PATH` (default: predictions.db)
- `MODELS_DIR` (default: models/)
