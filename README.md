# AAVAIL Revenue Forecast – IBM AI Workflow Capstone

Forecasts revenue for the next 30 days, from any date, for all countries combined or for each of the top ten countries, with a 95% range. Served through a Flask API and packaged in Docker.

## Reports

- [Part 1 – Data investigation](reports/part1_data_investigation.pdf) (business case, hypotheses, EDA)
- [Part 2 – Model comparison](reports/part2_model_comparison.pdf) (baseline vs four models, cross-validation)
- [Part 3 – Final report](reports/part3_final_report.pdf) (production results, monitoring, recommendations)

## Project structure

```
data/cs-train/            training data (Nov 2017 – Jul 2019)
data/cs-production/       production data (Aug – Dec 2019)
reports/                  charts, monitoring summary and the Part 1–3 reports (PDF)
solution-guidance/
    cslib.py              data ingestion (fetch_data, fetch_ts) and feature engineering
    eda.py, checks.py     exploratory analysis and data-quality checks
    compare_models.py     model comparison on a time-based split (with baseline chart)
    cv_models.py          time-series cross-validation of all models
    model.py              train / load / predict (Ridge, one model per country)
    logger.py             training and prediction logs
    app.py                Flask API (/train, /predict, /logs)
    monitor.py            post-production performance and drift monitoring
    run_tests.py          runs all unit tests
    unittests/            tests for the API, the model and the logging
Dockerfile
requirements.txt
```

## Run with Docker

```
docker build -t aavail-revenue .
docker run --rm aavail-revenue python run_tests.py
docker run -d -p 8080:8080 --name aavail aavail-revenue
curl "http://localhost:8080/predict?country=all&year=2019&month=05&day=15"
curl "http://localhost:8080/predict?country=united_kingdom&year=2019&month=07&day=20"
curl -X POST -H "Content-Type: application/json" -d '{"mode":"test"}' http://localhost:8080/train
curl "http://localhost:8080/logs/predict-YYYY-MM.log"
```

## Run locally (Python 3.14)

```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd solution-guidance
python3 run_tests.py      # all unit tests
python3 model.py          # train production models
python3 app.py            # start the API on port 8080
python3 monitor.py        # production monitoring report
```

## Where each review question is answered

| Review question | Where |
|---|---|
| Unit tests for the API | `solution-guidance/unittests/test_api.py` |
| Unit tests for the model | `solution-guidance/unittests/test_model.py` |
| Unit tests for the logging | `solution-guidance/unittests/test_logger.py` |
| All tests run with one script and pass | `solution-guidance/run_tests.py` (17 tests, OK locally and in Docker) |
| Mechanism to monitor performance | `solution-guidance/monitor.py` → `reports/monitoring_all.png`, `reports/monitoring_summary.csv` |
| Tests isolated from production models and logs | `test=True` / `mode=test` writes `test-` models and `test-` logs only |
| API predicts for one country and for all countries | `/predict?country=all` or `/predict?country=<country>` |
| Data ingestion as a function | `fetch_data` and `fetch_ts` in `solution-guidance/cslib.py` |
| Multiple models compared | `compare_models.py`, `cv_models.py`, `reports/part2_model_comparison.pdf` |
| EDA with visualisations | `eda.py`, `checks.py`, `reports/*.png`, `reports/part1_data_investigation.pdf` |
| Everything containerised in a working Docker image | `Dockerfile` |
| Visual comparison with the baseline | `reports/model_comparison_all.png`, `reports/monitoring_all.png` |

## Results

- **Model:** Selected Ridge (alpha=10), retrained on the full dataset, with one model per top-ten country plus an aggregate "all" model.
- **Production accuracy:** All countries combined: Predictions missed actual 30-day revenue by an average of 29,462—roughly 12.3% of revenue. Looking at larger errors (RMSE), the model scored 38,274 compared to 63,893 for the rule of thumb—about 40% more accurate.
- **Limits:** The simple rule of thumb actually did better in Ireland (Eire), Germany, and Norway. For the company-wide forecast, actual sales fell inside the range 80.6% of the time—meaning our current range is a bit too narrow.
