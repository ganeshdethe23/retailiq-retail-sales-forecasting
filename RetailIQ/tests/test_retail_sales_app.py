"""
Unit tests for RetailIQ.

ALL DATA IN THIS FILE IS SYNTHETIC (generated with fixed seeds) and exists only to test the
software. It is not real business data and no result here is a model result.

Run:  python -m pytest
"""
import numpy as np
import pandas as pd
import pytest

import retail_sales_app as app


# ----------------------------------------------------------------------------- synthetic fixtures
def make_csv(rows: str) -> bytes:
    return rows.encode("utf-8")


@pytest.fixture
def good_csv() -> bytes:  # SYNTHETIC
    return make_csv(
        "Order Date,Item Name,Qty,Unit Price,Total Amount,Invoice No\n"
        "2025-01-01,Tea,2,10,20,A1\n2025-01-01,Rice,1,50,50,A2\n2025-01-02,Tea,3,10,30,A3\n")


def synthetic_daily(n_days=200, seed=0, start="2024-01-01") -> pd.Series:  # SYNTHETIC
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n_days, freq="D")
    base = 100 + 30 * (idx.dayofweek >= 5) + rng.normal(0, 5, n_days)
    return pd.Series(np.clip(base, 0, None), index=idx, name="sales")


def synthetic_panel(n_series=3, n_days=150, H=7, seed=1) -> "app.Panel":  # SYNTHETIC
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_days + H, freq="D")
    Y = np.full((n_series, n_days + H), np.nan)
    for s in range(n_series):
        Y[s, :n_days] = 50 * (s + 1) + 10 * (dates[:n_days].dayofweek >= 5) + rng.normal(0, 3, n_days)
    Y = np.clip(Y, 0, None)
    return app.Panel(dates=dates, series=pd.DataFrame({"series_id": range(n_series)}), Y=Y, n_obs=n_days,
                     day_feats=app.calendar_day_features(dates, seasonal=False), sd_feats={}, static_cols=[], cat_cols=["dow"],
                     train_day_mask=np.concatenate([np.ones(n_days, bool), np.zeros(H, bool)]), min_train_days=28)


class FakeState(dict):
    def __getattr__(self, k):
        return self[k]


# ----------------------------------------------------------------------------- upload validation
def test_valid_csv_is_read_as_text(good_csv):
    df, info = app.validate_and_read_csv(good_csv, "sales.csv")
    assert info["n_rows"] == 3 and info["n_cols"] == 6
    assert all(df[c].dtype == object or str(df[c].dtype).startswith("str") for c in df.columns)


def test_empty_file_rejected():
    with pytest.raises(app.UploadError):
        app.validate_and_read_csv(b"", "x.csv")


def test_header_only_rejected():
    with pytest.raises(app.UploadError):
        app.validate_and_read_csv(b"date,sales\n", "x.csv")


def test_oversized_file_rejected(good_csv):
    with pytest.raises(app.UploadError, match="limit"):
        app.validate_and_read_csv(good_csv, "x.csv", max_mb=0.00001)


def test_row_limit_enforced(good_csv):
    with pytest.raises(app.UploadError, match="rows"):
        app.validate_and_read_csv(good_csv, "x.csv", max_rows=2)


@pytest.mark.parametrize("name", ["data.xlsx", "script.py", "data.csv.exe", "noext"])
def test_wrong_extension_rejected(name, good_csv):
    with pytest.raises(app.UploadError):
        app.validate_and_read_csv(good_csv, name)


@pytest.mark.parametrize("payload", [b"PK\x03\x04abcdef", b"%PDF-1.4 abc", b"MZ\x90\x00\x03", b"\x7fELF\x02\x01"])
def test_binary_and_executable_content_rejected(payload):
    with pytest.raises(app.UploadError):
        app.validate_and_read_csv(payload, "fake.csv")


def test_nul_bytes_rejected():
    with pytest.raises(app.UploadError):
        app.validate_and_read_csv(b"a,b\n1,\x00\x00\x002\n", "x.csv")


def test_semicolon_delimiter_and_latin1():
    raw = "Datum;Produkt;Menge\n01.01.2025;Käse;3\n02.01.2025;Brot;2\n".encode("latin-1")
    df, info = app.validate_and_read_csv(raw, "de.csv")
    assert info["delimiter"] == ";" and df.shape == (2, 3) and df.loc[0, "Produkt"] == "Käse"


def test_filename_is_sanitised_for_display_only(good_csv):
    _, info = app.validate_and_read_csv(good_csv, "../../etc/passwd<script>.csv")
    assert "/" not in info["display_name"] and "<" not in info["display_name"] and ".." not in info["display_name"].split(".")[0]


def test_duplicate_and_blank_headers_are_made_unique():
    df, _ = app.validate_and_read_csv(b"a,a,\n1,2,3\n", "x.csv")
    assert len(set(df.columns)) == 3


def test_upload_never_touches_disk(good_csv, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app.validate_and_read_csv(good_csv, "evil_retail_sales_app.py.csv")
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- artifact paths / sanitising
def test_artifact_paths_are_allow_listed():
    assert app.artifact_path("models", "kaggle_final_model.joblib").name == "kaggle_final_model.joblib"
    for kind, name in (("models", "../retail_sales_app.py"), ("models", "retail_sales_app.py"), ("..", "x"), ("reports", "evil.joblib")):
        with pytest.raises(ValueError):
            app.artifact_path(kind, name)


def test_csv_formula_injection_neutralised():
    df = pd.DataFrame({"product": ["=HYPERLINK(1)", "+cmd", "Tea"], "qty": [1, 2, 3]})
    out = app.sanitize_df_for_export(df)
    assert out["product"].tolist() == ["'=HYPERLINK(1)", "'+cmd", "Tea"] and out["qty"].tolist() == [1, 2, 3]


def test_markdown_escape():
    assert "\\$" in app.md_escape("$100") and "\\*" in app.md_escape("**x**")


# ----------------------------------------------------------------------------- column detection & mapping
def test_detect_common_synonyms(good_csv):
    df, _ = app.validate_and_read_csv(good_csv, "s.csv")
    det = app.detect_columns(df)
    assert det["date"]["column"] == "Order Date" and det["sales"]["column"] == "Total Amount"
    assert det["quantity"]["column"] == "Qty" and det["product"]["column"] == "Item Name"
    assert det["price"]["column"] == "Unit Price" and det["transaction_id"]["column"] == "Invoice No"
    assert det["store"]["column"] is None  # absent fields are not invented


def test_one_column_cannot_have_two_meanings():
    df = pd.DataFrame({"date": ["2025-01-01"], "amount": ["5"]})
    errs, _ = app.validate_mapping(df, {"date": "date", "sales": "amount", "quantity": "amount"})
    assert any("only one meaning" in e for e in errs)


def test_mapping_requires_a_measure():
    df = pd.DataFrame({"date": ["2025-01-01"], "x": ["a"]})
    errs, warns = app.validate_mapping(df, {"date": "date", "product": "x"})
    assert errs
    errs2, warns2 = app.validate_mapping(df.assign(s="1"), {"sales": "s"})
    assert not errs2 and warns2  # no date -> warning only


def test_date_like_column_is_found_by_content():
    df = pd.DataFrame({"when": ["2025-01-01", "2025-01-02", "2025-01-03"] * 10, "amount": ["1", "2", "3"] * 10})
    det = app.detect_columns(df)
    assert det["date"]["column"] == "when" and det["date"]["uncertain"]


# ----------------------------------------------------------------------------- parsing
def test_numeric_parsing_variants():
    s = pd.Series(["₹1,200.50", "(300)", " 45 ", "abc", None, "Rs. 10"])
    out = app.to_numeric_safe(s)
    assert out[0] == 1200.5 and out[1] == -300 and out[2] == 45 and np.isnan(out[3]) and np.isnan(out[4]) and out[5] == 10
    assert app.to_numeric_safe(pd.Series(["12,5", "3,75", "1,5"])).tolist() == [12.5, 3.75, 1.5]


def test_date_parsing_dayfirst_autodetect_and_invalid():
    d, info = app.parse_dates(pd.Series(["31/01/2025", "01/02/2025", "garbage", "", "01/01/1900"]))
    assert info["dayfirst"] and d[0] == pd.Timestamp("2025-01-31") and d[1] == pd.Timestamp("2025-02-01")
    assert d.isna().tolist()[2:] == [True, True, True] and info["out_of_range"] == 1


def test_ambiguous_dates_are_reported_not_hidden():
    d, info = app.parse_dates(pd.Series(["03/04/2025", "05/06/2025"]))
    assert info["ambiguous"]
    d2, _ = app.parse_dates(pd.Series(["03/04/2025"]), mode="day_first")
    assert d2[0] == pd.Timestamp("2025-04-03")


# ----------------------------------------------------------------------------- cleaning
def _prep(df, mapping, **kw):
    return app.prepare_data(df.astype(str).where(df.notna(), None), mapping, **kw)


def test_invalid_dates_and_missing_numbers_are_counted_not_zeroed():
    raw = pd.DataFrame({"d": ["2025-01-01", "bad", "2025-01-03", "2025-01-04"], "s": ["10", "20", "x", None]})
    p = _prep(raw, {"date": "d", "sales": "s"})
    assert p.info["invalid_dates"] == 1 and len(p.df) == 3
    assert p.df["sales"].isna().sum() == 2  # 'x' and the empty cell stay missing (the bad-date row is excluded)
    assert (p.df["sales"].fillna(-1) != 0).all()  # never silently zero
    assert any(c["step"] == "Dates" for c in p.info["cleaning_log"])


def test_revenue_derived_only_when_valid():
    ok = pd.DataFrame({"d": ["2025-01-01"] * 10, "q": ["2"] * 10, "p": ["5"] * 10})
    p = _prep(ok, {"date": "d", "quantity": "q", "price": "p"})
    assert p.info["sales_derived"] and p.df["sales"].tolist() == [10.0] * 10
    bad = ok.assign(p=["-5"] * 10)
    p2 = _prep(bad, {"date": "d", "quantity": "q", "price": "p"})
    assert "sales" not in p2.df.columns and p2.info["measures"] == ["quantity"]


def test_sales_only_does_not_invent_quantity_or_price():
    p = _prep(pd.DataFrame({"d": ["2025-01-01"], "s": ["5"]}), {"date": "d", "sales": "s"})
    assert not {"quantity", "price", "cost", "profit"} & set(p.df.columns)


def test_negative_and_duplicate_handling_is_opt_in():
    raw = pd.DataFrame({"d": ["2025-01-01"] * 3, "s": ["5", "5", "-5"]})
    p = _prep(raw, {"date": "d", "sales": "s"})
    assert len(p.df) == 3 and p.info["n_negative"] == 1
    p2 = _prep(raw, {"date": "d", "sales": "s"}, exclude_negative=True, drop_exact_duplicates=True)
    assert len(p2.df) == 1 and len(p2.info["cleaning_log"]) == 2


def test_dataset_classification():
    base = pd.DataFrame({"d": pd.date_range("2025-01-01", periods=5).astype(str), "s": ["1"] * 5})
    assert _prep(base, {"date": "d", "sales": "s"}).info["dataset"]["kind"] == "daily_aggregated"
    dup = pd.concat([base, base])
    assert _prep(dup, {"date": "d", "sales": "s"}).info["dataset"]["kind"] == "transaction"
    nod = _prep(base, {"sales": "s"})
    assert nod.info["dataset"]["kind"] == "no_date" and not nod.info["dataset"]["can_forecast"]
    inv = _prep(pd.DataFrame({"sku": ["a"], "stock": ["5"]}), {"product": "sku", "_inventory": ["stock"]})
    assert inv.info["dataset"]["kind"] == "inventory" and not inv.info["dataset"]["can_forecast"]


def test_kpis_hide_unsupported_items():
    p = _prep(pd.DataFrame({"d": ["2025-01-01", "2025-01-02"], "s": ["5", "6"]}), {"date": "d", "sales": "s"})
    labels = [k["label"] for k in app.compute_kpis(p.df, p.info)]
    assert "Units sold" not in labels and "Transactions" not in labels and "Unique products" not in labels
    assert not any("profit" in l.lower() or "margin" in l.lower() for l in labels)


def test_recommendations_do_not_claim_unavailable_things():
    rng = np.random.default_rng(3)  # SYNTHETIC
    days = pd.date_range("2024-01-01", periods=120)
    df = pd.DataFrame({"date": np.repeat(days, 3), "product": np.tile(["A", "B", "C"], 120), "sales": rng.integers(5, 50, 360).astype(float)})
    text = " ".join(r["title"] + r["text"] for r in app.generate_recommendations(df, "sales")).lower()
    assert "profit" not in text and "reorder" not in text and "stock-out" not in text


# ----------------------------------------------------------------------------- metrics
def test_metric_values():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 30.0])
    assert app.mae(y, p) == pytest.approx(4 / 3)
    assert app.rmse(y, p) == pytest.approx(np.sqrt(8 / 3))
    assert app.wape(y, p) == pytest.approx(4 / 60 * 100)
    assert app.rmsle(y, p) == pytest.approx(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))
    assert app.bias_pct(y, p) == pytest.approx(0.0)


def test_metrics_handle_zero_and_negative():
    assert np.isnan(app.wape([0, 0], [1, 1]))  # undefined, not 0 or inf
    assert np.isnan(app.rmsle([-1.0, 2.0], [1.0, 2.0]))  # negative actual -> documented NaN
    assert app.rmsle([0.0, 5.0], [-3.0, 5.0]) == pytest.approx(0.0)  # -3 is clipped to 0 for RMSLE only
    m = app.compute_metrics([1.0, 2.0], [-1.0, 2.0])
    assert m["n_negative_pred"] == 1 and np.isfinite(m["RMSLE"])


def test_metrics_ignore_nan_pairs_and_check_shapes():
    assert app.mae([1, np.nan, 3], [1, 5, 4]) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        app.mae([1, 2], [1])


# ----------------------------------------------------------------------------- feature engineering & leakage
def test_lag_and_rolling_values_are_correct():
    panel = synthetic_panel()
    Yl = app.to_log_matrix(panel.Y)
    d = 60
    X, sid, did = app.build_feature_frame(panel, [d], Yl)
    s = 1
    row = X[(sid == s)].iloc[0]
    assert row["lag_1"] == pytest.approx(Yl[s, d - 1], rel=1e-5) and row["lag_7"] == pytest.approx(Yl[s, d - 7], rel=1e-5)
    assert row["rmean_7"] == pytest.approx(Yl[s, d - 7:d].mean(), rel=1e-4)  # window ENDS at d-1
    assert row["rmean_28"] == pytest.approx(Yl[s, d - 28:d].mean(), rel=1e-4)
    assert row["dow_mean_4w"] == pytest.approx(np.mean([Yl[s, d - k] for k in (7, 14, 21, 28)]), rel=1e-4)


def test_target_day_value_never_used_as_feature():
    panel = synthetic_panel()
    Yl = app.to_log_matrix(panel.Y)
    d = 80
    X1, _, _ = app.build_feature_frame(panel, [d], Yl)
    Y2 = Yl.copy()
    Y2[:, d:] = 999.0  # change the target day AND everything after it
    X2, _, _ = app.build_feature_frame(panel, [d], Y2)
    pd.testing.assert_frame_equal(X1, X2)


def test_features_are_per_series_not_mixed():
    panel = synthetic_panel(n_series=2)
    Yl = app.to_log_matrix(panel.Y)
    X, sid, _ = app.build_feature_frame(panel, [50], Yl)
    assert X.loc[sid == 0, "lag_1"].iloc[0] == pytest.approx(Yl[0, 49], rel=1e-5)
    assert X.loc[sid == 1, "lag_1"].iloc[0] == pytest.approx(Yl[1, 49], rel=1e-5)


def test_too_early_target_day_rejected():
    panel = synthetic_panel()
    with pytest.raises(ValueError):
        app.build_feature_frame(panel, [10], app.to_log_matrix(panel.Y))


def test_recursive_forecast_ignores_future_actuals():
    panel = synthetic_panel(n_days=120, H=7)
    Yl = app.to_log_matrix(panel.Y)
    origin = 100
    Xtr, ytr = app.make_training_set(panel, Yl, 28, origin)
    model = app.make_model("Ridge", panel, len(ytr))
    model.fit(Xtr, ytr)
    f1 = app.recursive_forecast(model, panel, Yl, origin, 7)
    Y2 = Yl.copy()
    Y2[:, origin + 1:] = 123.0  # corrupt every day after the origin
    f2 = app.recursive_forecast(model, panel, Y2, origin, 7)
    np.testing.assert_allclose(f1, f2)
    assert (f1 >= 0).all()


def test_seasonal_naive_uses_only_past_values():
    panel = synthetic_panel()
    f = app.seasonal_naive_forecast(panel.Y, 100, 14)
    for h in range(1, 15):
        src = 100 + h - 7 * int(np.ceil(h / 7))
        assert src <= 100
        np.testing.assert_allclose(f[:, h - 1], panel.Y[:, src])


def test_split_plan_is_chronological_and_non_overlapping():
    plan = app.plan_splits(n_obs=200, H=14, n_folds=2, min_train_days=28)
    o = plan["fold_origins"]
    assert o == sorted(o) and o[1] + 14 == plan["hold_origin"] and plan["hold_origin"] + 14 == 199
    assert app.plan_splits(n_obs=60, H=14, n_folds=2, min_train_days=28) is None


def test_comparison_pipeline_runs_and_holdout_is_last():
    panel = synthetic_panel(n_series=2, n_days=160, H=7)
    res = app.run_comparison(panel, 7, [app.BASELINE, "Ridge", "HistGradientBoosting"], selection_metric="WAPE_%",
                             n_folds=2, with_importance=True)
    assert res["selected"] in set(res["val_summary"]["model"])
    last_val_end = max(w[1] for w in res["plan"]["fold_windows"])
    assert res["plan"]["holdout_window"][0] > last_val_end
    assert res["plan"]["holdout_window"][1] == panel.dates[panel.n_obs - 1]
    # holdout is scored ONLY for the baseline and the selected model
    assert set(res["holdout_table"]["model"]) <= {app.BASELINE, res["selected"]}
    assert res["future"].shape == (2, 7) and (res["future"] >= 0).all()


def test_failed_model_is_reported_and_others_continue(monkeypatch):
    panel = synthetic_panel(n_series=1, n_days=140, H=7)
    original = app.make_model

    def broken(name, *a, **k):
        if name == "Random Forest":
            raise RuntimeError("boom")
        return original(name, *a, **k)

    monkeypatch.setattr(app, "make_model", broken)
    res = app.run_comparison(panel, 7, [app.BASELINE, "Random Forest", "Ridge"], "WAPE_%", 1, with_importance=False)
    assert "Random Forest" in res["errors"] and "Ridge" in set(res["val_summary"]["model"])


# ----------------------------------------------------------------------------- business forecasting
def test_readiness_levels():
    assert app.forecast_readiness(20, 14)["level"] == "none"
    assert app.forecast_readiness(60, 14)["level"] == "baseline"
    assert app.forecast_readiness(120, 14)["level"] == "ml"


def test_too_little_history_raises():
    with pytest.raises(app.InsufficientDataError):
        app.forecast_business_series(synthetic_daily(20), 7)


def test_baseline_only_forecast_is_flagged_not_validated():
    out = app.forecast_business_series(synthetic_daily(45), 14)
    assert out["model"] == app.BASELINE and out["reliability"] == "Not validated" and len(out["forecast"]) == 14
    assert any("NOT validated" in w for w in out["warnings"])


def test_ml_forecast_shape_dates_and_nonnegative():
    daily = synthetic_daily(200)
    out = app.forecast_business_series(daily, 14)
    f = out["forecast"]
    assert len(f) == 14 and f["date"].iloc[0] == daily.index[-1] + pd.Timedelta(days=1) and (f["forecast"] >= 0).all()
    assert out["result"]["holdout_table"]["model"].isin([app.BASELINE, out["model"]]).all()
    assert len(app.weekly_blocks(f)) == 2


def test_all_zero_history_does_not_crash():
    out = app.forecast_business_series(pd.Series(0.0, index=pd.date_range("2024-01-01", periods=120)), 7)
    assert (out["forecast"]["forecast"] == 0).all()


# ----------------------------------------------------------------------------- session handling
def test_clear_session_removes_customer_data_only(monkeypatch):
    state = FakeState({"biz_raw": 1, "biz_prep": 2, "biz_fc": 3, "biz_flt_stores": ["a"], "biz_uploader_n": 0, "biz_uploader_0": "file",
                       "biz_currency": "$", "mode": "Business Mode", "ml_results": {"x": 1}})
    monkeypatch.setattr(app.st, "session_state", state)
    app.clear_business_session()
    assert not {"biz_raw", "biz_prep", "biz_fc", "biz_flt_stores"} & set(state)
    assert state["biz_uploader_n"] == 1 and state["biz_currency"] == "$"
    assert state["ml_results"] == {"x": 1}  # Kaggle results are separate from customer data


# ----------------------------------------------------------------------------- artifacts
def test_artifact_compatibility_checks():
    good = dict(app._env_versions(), data_signature="abc")
    assert app.check_artifact_meta(good, "abc")[0]
    assert not app.check_artifact_meta(dict(good, app_version="0.0.1"))[0]
    assert not app.check_artifact_meta(dict(good, sklearn="0.1.0"))[0]
    assert not app.check_artifact_meta(good, "different")[0]


# ----------------------------------------------------------------------------- Kaggle-shaped synthetic bundle
def synthetic_kaggle_bundle():  # SYNTHETIC, tiny, Kaggle-shaped
    rng = np.random.default_rng(5)
    dates = pd.date_range("2016-01-01", periods=60)
    rows = [(d, s, f, float(rng.integers(0, 30)), int(rng.integers(0, 3))) for d in dates for s in (1, 2) for f in ("A", "B")]
    train = pd.DataFrame(rows, columns=["date", "store_nbr", "family", "sales", "onpromotion"])
    train["family"] = train["family"].astype("category")
    stores = pd.DataFrame({"store_nbr": [1, 2], "city": ["Quito", "Cuenca"], "state": ["Pichincha", "Azuay"], "type": ["D", "B"], "cluster": [13, 8]})
    hol = pd.DataFrame({"date": pd.to_datetime(["2016-01-10", "2016-01-20", "2016-02-01"]), "type": ["Holiday", "Holiday", "Holiday"],
                        "locale": ["National", "Local", "National"], "locale_name": ["Ecuador", "Quito", "Ecuador"],
                        "description": ["x", "y", "z"], "transferred": [False, False, True]})
    test = pd.DataFrame({"id": range(64), "date": np.repeat(pd.date_range("2016-02-29", periods=16), 4),
                         "store_nbr": np.tile([1, 1, 2, 2], 16), "family": np.tile(["A", "B"], 32), "onpromotion": 1})
    return {"train": train, "stores": stores, "test": test, "oil": None, "holidays": hol, "transactions": None, "sample": None}


def test_kaggle_panel_shape_and_holiday_rules():
    b = synthetic_kaggle_bundle()
    p = app.build_kaggle_panel(b, 16)
    assert p.Y.shape == (4, 60 + 16) and p.n_obs == 60 and np.isnan(p.Y[:, 60:]).all()
    dates = list(p.dates)
    assert p.day_feats["is_nat_holiday"].iloc[dates.index(pd.Timestamp("2016-01-10"))] == 1
    assert p.day_feats["is_nat_holiday"].iloc[dates.index(pd.Timestamp("2016-02-01"))] == 0  # transferred away
    # local holiday applies to Quito's series only
    j = dates.index(pd.Timestamp("2016-01-20"))
    assert p.sd_feats["local_holiday"][0, j] == 1 and p.sd_feats["local_holiday"][2, j] == 0
    assert p.meta["promo_source"].startswith("test.csv")
    # future promotions come from test.csv, past from train
    assert p.sd_feats["onpromotion"][0, 60] == 1


def test_kaggle_panel_has_no_target_leakage_in_features():
    p = app.build_kaggle_panel(synthetic_kaggle_bundle(), 16)
    Yl = app.to_log_matrix(p.Y)
    d = 45
    X1, _, _ = app.build_feature_frame(p, [d], Yl)
    Y2 = Yl.copy()
    Y2[:, d:] = 77.0
    X2, _, _ = app.build_feature_frame(p, [d], Y2)
    pd.testing.assert_frame_equal(X1, X2)


def test_missing_kaggle_files_screen_data(monkeypatch, tmp_path):
    monkeypatch.setattr(app, "RAW_DIR", tmp_path)
    assert not app.kaggle_data_available()
    status = app.kaggle_file_status()
    assert (~status["Found"]).all() and set(status["Required"]) == {"yes", "optional"}


# =============================================================================================
# v1.1 additions: chronological splits, 200 MB chunked upload, dark/light theme
# (all data below is SYNTHETIC, fixed seeds, used only to test the software)
# =============================================================================================
import io
import pathlib
import tomllib


# ----------------------------------------------------------------------------- split percentages & plan
@pytest.mark.parametrize("pcts,ok", [((80, 10, 10), True), ((70, 15, 15), True), ((60, 20, 20), True), ((50, 25, 25), True),
                                     ((80, 10, 5), False), ((80, 15, 10), False), ((0, 50, 50), False), ((-10, 60, 50), False),
                                     ((95, 3, 2), False), ((30, 35, 35), False), ((100, 0, 0), False)])
def test_split_percentage_validation(pcts, ok):
    good, msg = app.validate_split_percentages(*pcts)
    assert good is ok
    if not ok:
        assert msg and msg != "ok"


def test_split_percentages_must_total_100_with_clear_message():
    good, msg = app.validate_split_percentages(80, 10, 5)
    assert not good and "95" in msg and "100%" in msg
    assert not app.validate_split_percentages(None, 10, 10)[0]
    assert not app.validate_split_percentages(float("nan"), 10, 10)[0]


def test_default_split_is_80_10_10():
    assert app.DEFAULT_SPLIT == (80, 10, 10)


def test_plan_is_contiguous_ordered_non_overlapping_and_complete():
    plan = app.plan_fraction_splits(1000, (80, 10, 10), min_train_days=28)
    (a0, a1), (b0, b1), (c0, c1) = plan["train"], plan["val"], plan["test"]
    assert (a0, a1, b0, b1, c0, c1) == (0, 799, 800, 899, 900, 999)
    assert a1 + 1 == b0 and b1 + 1 == c0 and c1 == 999


@pytest.mark.parametrize("n_obs", [150, 365, 1000, 1688, 2500])
def test_plan_partitions_every_day_exactly_once_for_many_settings(n_obs):
    for pcts in [(80, 10, 10), (70, 15, 15), (60, 25, 15), (50, 20, 30), (85, 5, 10)]:
        plan = app.plan_fraction_splits(n_obs, pcts, min_train_days=10)
        days = []
        for key in ("train", "val", "test"):
            a, b = plan[key]
            assert a <= b
            days.extend(range(a, b + 1))
        assert days == list(range(n_obs))  # sorted, no gaps, no overlap, nothing shuffled


def test_plan_rejects_bad_percentages_and_too_little_data():
    with pytest.raises(ValueError):
        app.plan_fraction_splits(1000, (80, 10, 5), 28)
    with pytest.raises(app.InsufficientDataError, match="at least 7"):
        app.plan_fraction_splits(60, (80, 10, 10), 10)  # 6 validation / 6 test days
    with pytest.raises(app.InsufficientDataError, match="target days"):
        app.plan_fraction_splits(120, (50, 25, 25), 365)


def test_split_table_dates_and_row_counts_match_the_plan():
    panel = synthetic_panel(n_series=3, n_days=200, H=7)
    plan = app.plan_fraction_splits(panel.n_obs, (80, 10, 10), panel.min_train_days)
    tab = app.split_table(panel, plan)
    assert list(tab["Split"]) == ["Train", "Validation", "Test"]
    assert list(tab["Calendar days"]) == [160, 20, 20]
    assert list(tab["Rows"]) == [160 * 3, 20 * 3, 20 * 3] and tab["Rows"].sum() == 200 * 3
    assert tab["Start"].iloc[1] == tab["End"].iloc[0] + pd.Timedelta(days=1).to_pytimedelta() or tab["Start"].iloc[1] > tab["End"].iloc[0]
    assert tab["Start"].iloc[2] > tab["End"].iloc[1]
    assert tab["Target rows"].iloc[0] == (160 - app.MAX_LAG) * 3  # warm-up days only supply lag history


# ----------------------------------------------------------------------------- walk-forward evaluation
def test_walk_forward_covers_segment_once_with_non_overlapping_windows():
    calls = []

    def fn(origin, h):
        calls.append((origin, h))
        return np.ones((2, h))

    pred, hz = app.walk_forward(fn, 100, 141, 16, 2)  # 42 days -> 16 + 16 + 10
    assert pred.shape == (2, 42) and (pred == 1).all()
    assert [c[1] for c in calls] == [16, 16, 10] and [c[0] for c in calls] == [99, 115, 131]
    assert hz.tolist() == list(range(1, 17)) * 2 + list(range(1, 11))


def test_walk_forward_windows_only_use_information_before_each_window():
    seen = []
    app.walk_forward(lambda o, h: (seen.append((o, o + h)) or np.zeros((1, h))), 50, 90, 10, 1)
    for (origin, last), start in zip(seen, range(50, 91, 10)):
        assert origin == start - 1 and last <= 90  # forecast starts right after the origin, never reaches back


def test_split_comparison_is_chronological_and_scores_test_once():
    panel = synthetic_panel(n_series=2, n_days=220, H=7)
    res = app.run_split_comparison(panel, 7, [app.BASELINE, "Ridge", "HistGradientBoosting"], (80, 10, 10), "WAPE_%")
    pl = res["plan"]
    assert pl["train"][1] < pl["val"][0] and pl["val"][1] < pl["test"][0] and pl["test"][1] == panel.n_obs - 1
    assert set(res["test_table"]["model"]) <= {app.BASELINE, res["selected"]}  # the test split is not used to compare all models
    assert set(res["val_summary"]["model"]) >= {app.BASELINE, "Ridge"}
    assert res["test_arrays"]["actual"].shape[1] == pl["test"][1] - pl["test"][0] + 1
    assert res["future"].shape == (2, 7) and (res["future"] >= 0).all()
    assert not res["errors"]


def test_changing_test_period_data_cannot_change_validation_or_selection():
    """Leakage test: validation numbers and the chosen model depend only on days before the test split."""
    p1 = synthetic_panel(n_series=2, n_days=220, H=7)
    p2 = synthetic_panel(n_series=2, n_days=220, H=7)
    t0 = app.plan_fraction_splits(p1.n_obs, (80, 10, 10), p1.min_train_days)["test"][0]
    p2.Y[:, t0:p2.n_obs] = p2.Y[:, t0:p2.n_obs] * 7 + 500  # corrupt only the test period
    r1 = app.run_split_comparison(p1, 7, [app.BASELINE, "Ridge"], (80, 10, 10), "WAPE_%", with_importance=False)
    r2 = app.run_split_comparison(p2, 7, [app.BASELINE, "Ridge"], (80, 10, 10), "WAPE_%", with_importance=False)
    cols = ["model", "MAE", "RMSE", "WAPE_%", "RMSLE"]
    pd.testing.assert_frame_equal(r1["val_summary"][cols], r2["val_summary"][cols])
    assert r1["selected"] == r2["selected"]
    assert r1["test_table"]["MAE"].iloc[0] != r2["test_table"]["MAE"].iloc[0]  # but the test score does reflect the test data


def test_changing_split_settings_changes_ranges_and_metrics():
    panel = synthetic_panel(n_series=2, n_days=240, H=7)
    a = app.run_split_comparison(panel, 7, [app.BASELINE, "Ridge"], (80, 10, 10), "WAPE_%", with_importance=False)
    b = app.run_split_comparison(panel, 7, [app.BASELINE, "Ridge"], (60, 20, 20), "WAPE_%", with_importance=False)
    assert a["plan"]["test"] != b["plan"]["test"] and a["plan"]["train"] != b["plan"]["train"]
    assert list(a["split_table"]["Calendar days"]) != list(b["split_table"]["Calendar days"])
    assert a["test_table"]["MAE"].iloc[0] != b["test_table"]["MAE"].iloc[0]


def test_failed_model_in_split_run_is_reported_and_others_continue(monkeypatch):
    panel = synthetic_panel(n_series=1, n_days=200, H=7)
    original = app.make_model

    def broken(name, *a, **k):
        if name == "Random Forest":
            raise RuntimeError("boom")
        return original(name, *a, **k)

    monkeypatch.setattr(app, "make_model", broken)
    res = app.run_split_comparison(panel, 7, [app.BASELINE, "Random Forest", "Ridge"], (80, 10, 10), "WAPE_%", with_importance=False)
    assert "Random Forest" in res["errors"] and "Ridge" in set(res["val_summary"]["model"])


def test_kaggle_lab_reports_insufficient_data_instead_of_crashing():
    with pytest.raises(app.InsufficientDataError):
        app.run_kaggle_lab(synthetic_kaggle_bundle(), ["Ridge"], (80, 10, 10))  # only 60 synthetic days


def test_training_window_logic_is_gone():
    import inspect
    assert "max_train_days" not in inspect.signature(app.run_comparison).parameters
    assert "max_train_days" not in inspect.getsource(app.run_split_comparison)


def test_split_widget_state_helpers(monkeypatch):
    state = FakeState({"ml_split_tr": 70, "ml_split_va": 20, "ml_split_te": 10})
    monkeypatch.setattr(app.st, "session_state", state)
    assert app._current_split() == (70, 20, 10)
    app._reset_splits()
    assert app._current_split() == (80, 10, 10)
    assert app._cfg_key((80, 10, 10), ["b", "a"]) == ((80.0, 10.0, 10.0), ("a", "b"))


# ----------------------------------------------------------------------------- 200 MB upload
def test_upload_limit_is_200mb_everywhere():
    assert app.MAX_UPLOAD_MB == 200
    cfg = tomllib.loads((pathlib.Path(app.__file__).parent / ".streamlit" / "config.toml").read_text())
    assert cfg["server"]["maxUploadSize"] == app.MAX_UPLOAD_MB
    assert app.validate_and_read_csv.__defaults__ is not None and app.MAX_UPLOAD_MB in app.validate_and_read_csv.__defaults__


def _big_csv(n=1000) -> bytes:
    rows = "\n".join(f"2025-01-{(i % 28) + 1:02d},Item{i % 17},{i % 9},{(i % 50) + 0.5}" for i in range(n))
    return ("date,product,qty,amount\n" + rows + "\n").encode()


def test_chunked_reading_gives_identical_result_to_single_read():
    raw = _big_csv(1000)
    whole, i1 = app.validate_and_read_csv(raw, "a.csv", chunk_rows=100_000)
    parts, i2 = app.validate_and_read_csv(raw, "a.csv", chunk_rows=7)
    pd.testing.assert_frame_equal(whole, parts)
    assert i1["chunks"] == 1 and i2["chunks"] == 143 and len(parts) == 1000


def test_row_limit_is_exact_and_never_truncates():
    raw = _big_csv(500)
    df, _ = app.validate_and_read_csv(raw, "a.csv", max_rows=500, chunk_rows=64)
    assert len(df) == 500  # exactly at the limit is accepted, complete
    with pytest.raises(app.UploadError, match="nothing was cut off"):
        app.validate_and_read_csv(raw, "a.csv", max_rows=499, chunk_rows=64)


def test_memory_safety_limit_aborts_with_clear_error():
    with pytest.raises(app.UploadError, match="memory safety limit"):
        app.validate_and_read_csv(_big_csv(5000), "a.csv", max_parsed_mb=0.01, chunk_rows=500)


def test_size_limit_boundary():
    raw = _big_csv(100)
    mb = len(raw) / 1024 / 1024
    assert len(app.validate_and_read_csv(raw, "a.csv", max_mb=mb + 0.001)[0]) == 100
    with pytest.raises(app.UploadError, match="limit"):
        app.validate_and_read_csv(raw, "a.csv", max_mb=mb - 0.001)


def test_malformed_rows_are_reported_not_hidden():
    raw = b"date,product,qty\n2025-01-01,A,1\n2025-01-02,B,2,EXTRA,FIELDS\n2025-01-03,C,3\n"
    df, info = app.validate_and_read_csv(raw, "a.csv")
    assert len(df) == 2 and any("SKIPPED" in w for w in info["warnings"])


def test_incremental_decoding_handles_multibyte_characters_across_blocks():
    raw = ("naïve,café\n" * 50).encode("utf-8")
    assert app._decodes_cleanly(raw, "utf-8", block=3)  # block boundaries fall inside 2-byte characters
    assert not app._decodes_cleanly(b"abc\xff\xfe", "utf-8", block=2)
    assert app.detect_encoding(raw) == "utf-8-sig"


def test_large_upload_still_never_writes_to_disk(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app.validate_and_read_csv(_big_csv(2000), "huge.csv", chunk_rows=100)
    assert list(tmp_path.iterdir()) == []


# ----------------------------------------------------------------------------- dark / light theme
def test_theme_text_contrast_meets_wcag_aa():
    for name, c in app.THEMES.items():
        assert app.contrast_ratio(c["text"], c["bg"]) >= 4.5, name
        assert app.contrast_ratio(c["text"], c["bg2"]) >= 4.5, name
        assert app.contrast_ratio(c["muted"], c["bg"]) >= 4.5, name
        assert app.contrast_ratio(c["muted"], c["bg2"]) >= 4.5, name
        assert app.contrast_ratio(c["on_accent"], c["accent"]) >= 4.5, name
        assert app.contrast_ratio(c["badge_fg"], c["badge_bg"]) >= 4.5, name
    assert app.contrast_ratio("#000000", "#FFFFFF") == pytest.approx(21.0)


def test_plotly_theme_differs_between_modes_and_matches_palette():
    light, dark = app.plotly_theme_layout(False), app.plotly_theme_layout(True)
    assert light["layout"]["template"] == "plotly_white" and dark["layout"]["template"] == "plotly_dark"
    for mode, th in (("light", light), ("dark", dark)):
        c = app.THEMES[mode]
        assert th["layout"]["paper_bgcolor"] == c["bg"] == th["layout"]["plot_bgcolor"]
        assert th["layout"]["font"]["color"] == c["text"] and th["axes"]["gridcolor"] == c["grid"]
    assert light["layout"]["paper_bgcolor"] != dark["layout"]["paper_bgcolor"]


class _FakeFig:
    def __init__(self):
        self.layout, self.x, self.y = {}, {}, {}

    def update_layout(self, **kw):
        self.layout.update(kw)
        return self

    def update_xaxes(self, **kw):
        self.x.update(kw)
        return self

    def update_yaxes(self, **kw):
        self.y.update(kw)
        return self


@pytest.mark.parametrize("dark", [False, True])
def test_every_chart_gets_themed_background_text_and_gridlines(dark, monkeypatch):
    monkeypatch.setattr(app.st, "session_state", FakeState({"ui_dark": dark}))
    c = app.THEMES["dark" if dark else "light"]
    fig = app._layout(_FakeFig(), "t", "x", "y")
    assert fig.layout["paper_bgcolor"] == c["bg"] and fig.layout["plot_bgcolor"] == c["bg"]
    assert fig.layout["font"]["color"] == c["text"] and fig.x["gridcolor"] == c["grid"] and fig.y["gridcolor"] == c["grid"]


def test_theme_css_is_complete_and_contains_no_formatting_leftovers():
    for dark in (False, True):
        css = app.build_theme_css(dark)
        c = app.THEMES["dark" if dark else "light"]
        assert "%(" not in css and c["bg"] in css and c["text"] in css and c["accent"] in css
        assert "stSidebar" in css and "stMetric" in css and "baseweb" in css
    assert "invert(" in app.build_theme_css(True) and "invert(" not in app.build_theme_css(False)


def test_theme_choice_persists_and_is_not_cleared_with_customer_data(monkeypatch):
    state = FakeState({"ui_dark": True, "biz_raw": 1, "biz_prep": 2, "biz_uploader_n": 0, "biz_currency": "$",
                       "ml_split_tr": 70, "ml_split_va": 20, "ml_split_te": 10})
    monkeypatch.setattr(app.st, "session_state", state)
    assert app.is_dark()
    app.clear_business_session()
    assert state["ui_dark"] is True and app.is_dark()
    assert (state["ml_split_tr"], state["ml_split_va"], state["ml_split_te"]) == (70, 20, 10)  # settings untouched
    assert "biz_raw" not in state
    state["ui_dark"] = False
    assert not app.is_dark() and app._pal() == app.PALETTE


def test_init_state_does_not_reset_existing_choices(monkeypatch):
    state = FakeState({"ui_dark": True, "ml_split_tr": 60, "ml_split_va": 20, "ml_split_te": 20})
    monkeypatch.setattr(app.st, "session_state", state)
    app.init_state()
    assert state["ui_dark"] is True and state["ml_split_tr"] == 60
    fresh = FakeState()
    monkeypatch.setattr(app.st, "session_state", fresh)
    app.init_state()
    assert fresh["ui_dark"] is False and (fresh["ml_split_tr"], fresh["ml_split_va"], fresh["ml_split_te"]) == (80, 10, 10)
