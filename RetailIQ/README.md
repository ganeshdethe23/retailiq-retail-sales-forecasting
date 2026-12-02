# RetailIQ — Retail Sales Intelligence & Forecasting Platform

RetailIQ is a Streamlit application with two clearly separated modes:

* **Business Mode** – a shopkeeper uploads their own sales CSV and gets a dashboard, data-quality report, forecasts and plain-language recommendations. No Python knowledge needed.
* **ML Lab Mode** – a college demonstration of a complete, leakage-conscious time-series machine-learning workflow on Kaggle's *Store Sales – Time Series Forecasting* data.

All application logic is in **one file: `retail_sales_app.py`**. There is no database and no SQL; everything uses Pandas/NumPy.

---

## 1. Folder structure

```
RetailIQ/
├── retail_sales_app.py        # the whole application
├── requirements.txt           # core dependencies
├── requirements-optional.txt  # LightGBM (optional)
├── pytest.ini
├── tests/test_retail_sales_app.py
├── .streamlit/config.toml     # upload limit (200 MB), XSRF protection, base theme
├── data/raw/                  # <- put the Kaggle CSV files here (not committed to Git)
├── artifacts/                 # created by the app: models/, reports/, processed/ (not committed)
├── Dockerfile                 # optional, untested
└── .gitignore
```

## 2. Setup on Windows (PowerShell, VS Code, Python 3.11)

```powershell
# 1. Create and activate a virtual environment (inside the project folder)
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
#   If activation is blocked:  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2. Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3. (Optional) install LightGBM so it joins the model comparison
python -m pip install -r requirements-optional.txt

# 4. Put the Kaggle files in data\raw\  (see section 4), then start the app
python -m streamlit run retail_sales_app.py

# 5. Run the tests
python -m pytest
```

**Customer CSV files are uploaded directly in the web page** — they do *not* go in `data/raw/`.

## 3. Business Mode (for shopkeepers)

Pages: **1 Upload & Mapping → Business Overview → Sales & Products → Data Quality → Forecasting → Recommendations**.

1. Upload a CSV (CSV only, **≤ 200 MB**, ≤ 2,000,000 rows). Everything is read in memory, in chunks; the app stops with a clear error (and never silently truncates) if the row limit or its estimated‑memory safety limit (2,000 MB) is exceeded. **These limits do not guarantee that your computer or host has enough memory for every accepted file** — a 200 MB upload can need roughly 1–3 GB of RAM while it is parsed and analysed (measured: a synthetic 187 MB / 1.3M‑row file peaked at about 0.9 GB for reading and 1.4 GB overall in my tests).
2. Preview it. The app guesses which column is Date / Sales / Quantity / Product / Category / Store / Promotion / Invoice ID / Unit price and shows its guess; **you confirm or correct** each one.
3. Cleaning rules are documented and opt-in where destructive (duplicates and negative values are kept unless you choose otherwise; outliers are flagged, never deleted).
4. Dashboards show only what your columns support — no store chart without a store column, no profit without cost data, etc.
5. Forecasts are trained **on your data, in memory, for that session**; the Kaggle model is never applied to your data.

Supported file kinds: *transaction-level*, *daily aggregated* (one row per date/product/store) and *inventory-only* (recognised, and explained as not forecastable). Without a date column you still get product/category/store summaries but no trends or forecast. If there is no sales column but quantity **and** unit price are valid, revenue = quantity × price (and is labelled "derived"); if only sales exists, no quantities, prices, costs or profit are invented.

Example layout (illustrative only):

| order_date | product_name | category | qty | unit_price | total_sales | store |
|---|---|---|---|---|---|---|
| 2025-01-02 | Tea 250g | Beverages | 3 | 95.0 | 285.0 | Main |

The recommendations page produces **Observations** (calculated facts), **Estimates** (model-based) and **Suggestions**, each with its evidence table. It does **not** compute profit, margins, stock-outs, reorder quantities or inventory turnover, because the needed cost/stock/lead-time data is not part of a sales file.

## 4. ML Lab Mode (college demonstration)

Download the Kaggle data and unzip the 7 files into `data/raw/`:
`train.csv, test.csv, stores.csv, oil.csv, holidays_events.csv, transactions.csv, sample_submission.csv`
(`train.csv` and `stores.csv` are required; the others are used when present.) If files are missing the app shows exactly which ones.

Verified by inspecting the real files: target `sales` (float, ≥ 0, 31.3 % zeros), time field `date` (2013‑01‑01 → 2017‑08‑15), 54 stores × 33 families = 1,782 series, 3,000,888 rows, no duplicate keys, 25 Dec absent every year, `test.csv` covers 2017‑08‑16 → 2017‑08‑31 with `onpromotion` but no `sales`.

### Configurable chronological train / validation / test split (v1.1)

The old "Training window" slider is gone. In **Train & evaluate** you set **Train % / Validation % / Test %** (default **80 / 10 / 10**; they must total exactly 100 — otherwise an error is shown and training is disabled; train ≥ 40 %, validation and test ≥ 5 % each, and each needs ≥ 7 days). A table shows each split's start date, end date, calendar days and row count *before* you train, and again in the results.

* The calendar is cut **in time order, never shuffled**; the three parts are contiguous and do not overlap.
* Every model is **fitted on the train split only** (all of it, no sub-windowing). Scaling/one‑hot encoding (Ridge) is fitted inside each fit, i.e. only on that model's training rows.
* Models and the seasonal‑naive baseline are **compared on the validation split** (walk‑forward: consecutive non‑overlapping windows of up to 16 days, each forecast recursively from the last day before it, without refitting). The model with the lowest validation RMSLE is selected. No tuning (fixed hyper‑parameters).
* The **test split is scored once**, only for the baseline and the already‑selected model. For this final test the selected model is refitted on train + validation (both strictly earlier than test). Validation and test metrics are shown in separate tables, next to in‑sample training metrics.
* After all evaluation, the selected model is refitted on all data to forecast 2017‑08‑16 → 08‑31 (this is the model saved to `artifacts/`).
* The first 28 days of the train split only provide lag history. Days absent from the file (25 Dec) are not counted or scored.
* Change the percentages and press **Train & evaluate** again to recompute every metric and chart; if the displayed results were made with different percentages the app says so, and results for settings you already ran in this session are kept and shown when you switch back.
* Insufficient data (e.g. a split leaving < 7 validation/test days or too few training days) produces a clear error instead of a crash.

Other workflow facts: models are seasonal‑naive baseline, Ridge, Random Forest, HistGradientBoosting (+ LightGBM if installed); targets are `log1p(sales)`; predictions are clipped at 0; features use only days before the target day (lags 1/7/14/21/28, rolling mean/std, zero share, per store × family), calendar, holidays (transferred ones handled), planned promotions (**assumption:** supplied in `test.csv`), oil price **lagged 16 days**; transactions are EDA‑only. Metrics: MAE, RMSE, WAPE, RMSLE (predictions < 0 clipped to 0 for RMSLE only; NaN if any actual is negative), bias %. Outputs: split table, comparison tables/charts, actual vs predicted, residuals, error by store/family, accuracy by horizon, permutation importance (no SHAP), computed business interpretation, forecast and CSV downloads. No prediction intervals are shown (none implemented or coverage‑tested).

### Actual results from real runs

Run in the development sandbox on the real Kaggle files (1 CPU core, ~4 GB RAM, Python 3.12, scikit‑learn 1.8.0, pandas 3.0.2, **LightGBM not installed**, seed 42). Your numbers may differ slightly with other library versions. The app regenerates this on your machine (`artifacts/reports/ml_lab_summary.json`).

**Split 80 / 10 / 10** — train 2013‑01‑01 → 2016‑09‑11 (1,350 days, 2,400,354 rows) · validation 2016‑09‑12 → 2017‑02‑27 (169 days, 299,376 rows) · test 2017‑02‑28 → 2017‑08‑15 (169 days, 301,158 rows). Total ≈ 480 s.

Validation (selection; walk‑forward 16‑day windows):

| Model | MAE | RMSE | WAPE % | RMSLE | Bias % |
|---|---|---|---|---|---|
| HistGradientBoosting (**selected**, lowest RMSLE) | 87.56 | 428.25 | 18.70 | 0.5526 | −2.8 |
| Random Forest | 93.22 | 474.21 | 19.91 | 0.6035 | −8.3 |
| Ridge | 137.89 | 663.92 | 29.46 | 0.6274 | +0.6 |
| Seasonal naive | 105.45 | 566.28 | 22.53 | 0.8787 | −4.0 |

Final test (scored once):

| Model | MAE | RMSE | WAPE % | RMSLE | Bias % |
|---|---|---|---|---|---|
| Seasonal naive | 95.30 | 390.44 | 19.71 | 0.5980 | −0.6 |
| HistGradientBoosting | 74.95 | 312.38 | 15.50 | 0.4421 | −0.8 |

In‑sample (last 28 train days, one‑step): WAPE 11.41 %, RMSLE 0.4162. Most important inputs (permutation importance on validation): `rmean_7`, `lag_1`, `onpromotion`.

**Split 70 / 15 / 15** (to show the setting changes the outcome) — train → 2016‑03‑27 · validation 2016‑03‑28 → 2016‑12‑05 · test 2016‑12‑06 → 2017‑08‑15 (253 days each for validation and test; the test now includes the December period). Validation: HistGradientBoosting RMSLE 0.4736 / WAPE 15.88 % (selected); Random Forest 0.4811 / 14.94 %; **Ridge 0.5528 / 50.01 % with RMSE 24,153 and +29.5 % bias — the linear model became unstable in recursive forecasting**; seasonal naive 0.6144 / 19.33 %. Test: seasonal naive MAE 109.53, RMSE 488.79, WAPE 22.47 %, RMSLE 0.8388; HistGradientBoosting MAE 83.61, RMSE 357.31, WAPE 17.15 %, RMSLE 0.5179. Time 456 s; peak process memory ≈ 3.1 GB.

Honest reading: the selected model beats the seasonal‑naive baseline on all metrics in both splits, but Random Forest and HistGradientBoosting are close (RF was better on MAE/WAPE in the 70/15/15 validation), absolute errors depend noticeably on which months fall in validation/test (the validation period contains the holiday season, with closures on 25 Dec/1 Jan), each configuration is a single chronological split, and training needs roughly 3 GB of RAM.

## 5. Testing

`python -m pytest` runs `tests/test_retail_sales_app.py` (102 tests). Coverage: CSV validation and hostile files, column detection/mapping, date/number parsing, cleaning rules, dataset classification, KPIs, metrics (zeros, negatives), feature correctness, **leakage tests** (changing the target day, later data, or the entire test period does not change features, forecasts, validation scores or model selection), recursive forecasting, rolling‑origin (Business Mode) and fraction splits (ML Lab: ordering, partition of every day exactly once, validation of percentages, insufficient data, walk‑forward window coverage, settings changing results), model‑failure handling, session clearing, artifact checks, the 200 MB limit (code and `config.toml` agree), chunked‑read equality, exact row limit without truncation, memory limit, malformed rows reported, multi‑byte decoding across blocks, WCAG contrast of both themes, Plotly theme values, theme persistence and non‑reset of settings. All test data is synthetic and labelled as such.

## 6. Deployment (GitHub + Streamlit Community Cloud)

1. Push the project to GitHub (`data/raw/` and generated artifacts are git‑ignored).
2. On share.streamlit.io create an app from the repo with main file `retail_sales_app.py`; dependencies come from `requirements.txt` (LightGBM only if you add it).
3. **Business Mode works immediately.** The Kaggle dataset is ~120 MB and is not in the repo, so ML Lab on Cloud shows the "files missing" screen unless you supply the data (e.g. a private storage download) — or you train locally and commit `artifacts/` built with the **same library versions** as the Cloud runtime so they are accepted as compatible (training itself is memory‑heavy — peak memory was not measured, it ran in a 3 GB sandbox — and may not fit free‑tier limits).
4. Hosting limits to expect: limited memory/CPU (a 200 MB upload or ML Lab training may exceed free‑tier memory), apps sleeping when idle. Keep `maxUploadSize` in `.streamlit/config.toml` and `MAX_UPLOAD_MB` in the app in sync; lower both on small hosts.

## 7. Privacy and security — what is and is not guaranteed

* Uploads are CSV‑only (extension, binary signatures and NUL bytes are checked), limited to 200 MB, 2,000,000 rows and an estimated‑memory cap, read in chunks, parsed in memory, never written to disk, never executed, never used as a path. The app only writes to a fixed allow‑list of its own artifact files, so an upload cannot overwrite `retail_sales_app.py`, models or configuration. No `eval`/`exec`. Text in downloaded CSVs is protected against spreadsheet‑formula injection; user text shown in Markdown is escaped; no customer text is placed in raw HTML. Local paths are hidden from error messages.
* Customer data lives in Streamlit **session state** (per browser session). It is not saved, there is no database, no accounts and no cross‑device history. It disappears when the session ends, the server restarts, or the user presses **Clear my data**. Python/host memory may not be wiped instantly and hosts can keep logs or backups, so permanent deletion is **not** guaranteed.
* Customer data is never put in `st.cache_*` (which is shared across sessions); only the public Kaggle data is cached.
* **A Streamlit uploader alone is not a complete multi‑user security system.** For a public deployment add hosting‑level controls: HTTPS, access control/authentication, per‑session CPU/memory limits, rate limiting and a clear privacy policy. Persistent customer accounts and long‑term storage would need extra infrastructure (database, authentication) that this version intentionally does not include.

## 7b. Dark / Light mode

A **Dark mode** toggle at the top of the sidebar switches the whole app (page, sidebar, inputs, tabs, buttons, metric cards, alerts, tables) and every Plotly chart (background, text, gridlines, hover labels, colour palette). The choice is stored in `st.session_state["ui_dark"]`, so it survives reruns and does not reset uploaded data, filters or ML settings; *Clear my data* does not touch it. Text/background colour pairs meet WCAG AA contrast (checked by tests). `config.toml` sets `base = "light"`; the toggle layers on top, so it overrides the browser/OS theme. Tables are drawn on a canvas that CSS cannot recolour directly, so in dark mode they are colour‑inverted by a CSS filter — **I could not view this in a browser, so please check the appearance of tables and widgets yourself.**

## 8. Known limitations and future work

* The Streamlit UI could not be launched in the environment where the code was written (see "Verification status" below); dark‑mode CSS targets Streamlit's internal element names, which can change between Streamlit versions.
* Business forecasts are one series at a time with calendar + sales‑history features; no price, festival or weather inputs, no prediction intervals.
* Day‑first/month‑first dates like 03/04/2025 are ambiguous; the app warns and lets you choose.
* ML Lab: one chronological split per run (results depend on which months fall in validation/test), fixed hyper‑parameters, Ridge can be unstable in long recursive forecasts, promotions in the forecast window assumed known, no earthquake/special‑event modelling, permutation importance instead of SHAP.
* Future: hierarchical reconciliation, intervals with measured coverage, hyper‑parameter search inside the validation folds only, authentication + database for persistent accounts.

## 9. Verification status (honest)

| Item | Status |
|---|---|
| ML Lab on the real Kaggle files with the new 80/10/10 and 70/15/15 splits (3 sklearn models + baseline) | **Run**, results above |
| Saved‑model inference (v1.1 artifacts) reproduces the training‑run forecast exactly | **Run** |
| 187 MB / 1.3M‑row synthetic CSV through read → detect → clean → KPIs → quality → recommendations; row‑limit abort; 237 MB file rejected | **Run** (memory/time figures above) |
| 102 unit tests | **Passed** — executed with a small stand‑in for `pytest` because the sandbox has no internet; run `python -m pytest` yourself |
| Every UI page function (incl. dark mode, split widgets, invalid split, stale results warning) | **Run with stand‑ins for Streamlit and Plotly** (finds Python errors and checks messages, not real rendering) |
| Actual Streamlit launch, widget behaviour, real Plotly rendering, **dark‑mode appearance** | **Not verified** |
| LightGBM path, Python 3.11, pandas 2.x / scikit‑learn 1.4–1.7 | **Not verified** (sandbox: Python 3.12, pandas 3.0, scikit‑learn 1.8) |
| Windows commands, Docker, Streamlit Cloud deployment | **Not verified** |

## 10. Resume‑ready description

**RetailIQ — Retail Sales Intelligence & Forecasting Platform** (Python, Pandas, NumPy, Scikit‑learn, LightGBM‑ready, Plotly, Streamlit)
* Built a two‑mode Streamlit product: a customer‑facing tool that ingests arbitrary retail CSVs up to 200 MB (chunked, memory‑guarded reading, schema detection, user‑confirmed column mapping, safe cleaning, data‑quality report, light/dark themes) and an ML lab for the Kaggle Store Sales dataset (3M rows, 1,782 series).
* Engineered leakage‑safe time‑series features (lags, rolling statistics, calendar, holiday, promotion, lagged‑oil) with recursive multi‑step forecasting, a configurable chronological train/validation/test split (default 80/10/10) and walk‑forward evaluation; test data never influences training or model selection.
* Compared a seasonal‑naive baseline with Ridge, Random Forest and gradient boosting using MAE, RMSE, WAPE and RMSLE; on the default split the selected model reduced test RMSLE from 0.598 to 0.442 and WAPE from 19.7 % to 15.5 % versus the baseline.
* Wrote 102 Pytest tests including leakage, hostile‑upload and accessibility‑contrast tests; documented privacy/security limits honestly.
