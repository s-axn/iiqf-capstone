# IIQF Capstone — PGPAT 2025 Batch II

End-to-end research pipeline on 8 NSE large-caps (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, ITC, LT, SUNPHARMA),
Yahoo Finance daily data 2020-11-26 → 2026-11-25, benchmark NIFTY 50.

| File | What it is |
|---|---|
| `Capstone_PGPAT2025_Notebook.ipynb` | **Main deliverable** — executed notebook, Phases A–I + conclusions |
| `Capstone_PGPAT2025_Report.html` | Same notebook as a standalone HTML report (open in any browser) |
| `outputs/tables/` | Every result table as CSV (data quality, indicator dictionary, metrics, ranked indicators, portfolio, forecasts…) |
| `outputs/figures/` | All figures as PNG |
| `outputs/selected_features_FROZEN.json` | Indicator set frozen on validation data before test evaluation |
| `outputs/final_report_for_human_review.json` | Supervisor-agent report (status `PENDING_HUMAN_REVIEW`) |
| `src/` + `build_notebook.py` | Source of each phase; `python build_notebook.py` re-assembles the notebook |
| `outputs/data_raw/` | Cached Yahoo downloads (delete to re-download) |

Re-run: `pip install -r requirements.txt && python build_notebook.py && jupyter nbconvert --to notebook --execute capstone.ipynb` (~6–10 min on 4 CPUs).

Design rules enforced and tested in the notebook: chronological splits (train ≤ 2023, validation 2024, test 2025→), no shuffling,
all scalers/imputers inside `Pipeline`s, causality unit-test for every indicator, label-alignment test, test set never used for selection,
rolling-origin forecasts, monthly out-of-sample portfolio back-test with 15 bps costs.
