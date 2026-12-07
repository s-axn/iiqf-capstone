# IIQF Capstone — PGPAT 2025 Batch II

End-to-end research pipeline on 8 NSE large-caps (RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, ITC, LT, SUNPHARMA),
Yahoo Finance daily data 2020-11-26 → 2026-11-25, benchmark NIFTY 50.

| File | What it is |
|---|---|
| `Capstone_PGPAT2025_Notebook.ipynb` | **Main deliverable** — executed notebook, Phases A–H + conclusions (results are saved inside it) |
| `requirements.txt` | Python dependencies |

Data is **not** stored in the repo: the notebook downloads it from Yahoo Finance on first run and caches it under `outputs/`
(git-ignored). The same folder receives the generated tables (CSV), figures (PNG), the frozen feature list and the supervisor-agent report.

## Re-run

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Capstone_PGPAT2025_Notebook.ipynb --output rerun.ipynb --ExecutePreprocessor.timeout=3300
```

Or open the notebook in Jupyter / VS Code and run all cells.

Needs internet access for Yahoo Finance and takes about 6–10 minutes on 4 CPUs. Re-downloaded prices may differ slightly
from those used in the saved notebook.

## Design rules enforced and tested in the notebook

Chronological splits (train ≤ 2023, validation 2024, test 2025 →), no shuffling, all scalers/imputers inside `Pipeline`s,
causality unit-test for every indicator, label-alignment test, test set never used for model or feature selection,
rolling-origin forecasts, monthly out-of-sample portfolio back-test with 15 bps costs.

*Research prototype — not investment advice. Forecasts are uncertain.*
