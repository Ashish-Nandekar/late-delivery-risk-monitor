# Late Delivery Risk Predictor

A Python portfolio project that estimates whether an order will arrive late. The Streamlit dashboard supports one-click examples, manual entry, and CSV batches of up to 100 orders. It also tracks actual delivery outcomes, changes in input data, and model performance.

**Stack** · FastAPI, Streamlit, scikit-learn, SQLite

## Run locally

Download the Olist dataset and follow the [data setup guide](data/README.md). From the repository root, run these commands in PowerShell to prepare the data, train the model, and start the API.

```powershell
python -m pip install -r requirements.txt
python -m src.data_prep
python -m src.train
python -m src.api
```

In a second terminal, set up and start the dashboard.

```powershell
python -m venv .venv-dashboard
.\.venv-dashboard\Scripts\python.exe -m pip install -r requirements-dashboard.txt
.\.venv-dashboard\Scripts\python.exe -m streamlit run src/dashboard.py
```

Open the [dashboard](http://localhost:8501) or the [API docs](http://127.0.0.1:8000/docs). If port 8000 is occupied, set `$env:API_PORT = "8001"` in both terminals before starting the services.

See the [installation guide](INSTALLATION.md) for macOS, Linux, and troubleshooting. Run tests with `python -m pytest` in the API environment.

## Model results

On 12,457 held-out Olist orders, the model identified 44.5% of late deliveries, and 6.8% of its alerts were correct. The displayed probabilities are uncalibrated estimates for the demo. Training writes the full evaluation to `reports/risk-v2_evaluation.json`.
