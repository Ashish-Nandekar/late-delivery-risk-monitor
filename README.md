# Late Delivery Risk Monitor

Predicts whether an order may arrive late at the time it is placed, logs predictions and outcomes, and monitors input quality and drift.

> Portfolio demo, not production software. Not validated on real shipments.

**Stack:** Python, scikit-learn, FastAPI, SQLite, Streamlit, pytest

## Data

[Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (CC BY-NC-SA 4.0). Download the CSVs into `data/raw/`; they are not included in this repo.

Target: `late_delivery` = delivered after the estimated date. Features use only information known when the order is placed. A test fails if post-delivery columns (delivery dates, review scores) are used.

## Results

| | Naive baseline | Model |
|---|---|---|
| Precision | `<fill in>` | `<fill in>` |
| Recall | `<fill in>` | `<fill in>` |

Time-ordered split. Full report: `reports/<file>`.

## Run

```bash
pip install -r requirements.txt
python -m src.train
uvicorn src.api.main:app --reload
streamlit run dashboard/app.py
pytest
```

## API

- `GET /health`
- `POST /predict`
- `POST /feedback`
- `GET /monitoring/summary`

## Monitoring

Input rejections by type, prediction-rate shift against a baseline, feature drift (PSI), and precision/recall from feedback only. An alert means "investigate", not "the model is wrong".

## Limitations

One Brazilian marketplace, 2016 to 2018. Not evidence that predictions prevent delays. Real use would need live data, calibration, a retraining policy, access control and a privacy review.
