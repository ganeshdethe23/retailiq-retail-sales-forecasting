"""
RetailIQ - Retail Sales Intelligence & Forecasting Platform
===========================================================

ALL application logic lives in this single file (by project requirement).

Run with:   python -m streamlit run retail_sales_app.py

Sections (search for "# === SECTION"):
  1. Configuration, logging, small utilities, safe artifact paths
  2. Metrics (MAE, RMSE, WAPE, RMSLE)
  3. CSV upload validation (in-memory, never written to disk)
  4. Column detection, mapping, cleaning, data-quality report
  5. Business analytics (KPIs, aggregations, recommendations)
  6. Forecasting engine (panel, leakage-safe features, models, validation)
  7. Business-mode forecasting for customer data
  8. Kaggle ML Lab (loading, EDA, training, artifacts)
  9. Plotly chart helpers
 10. Streamlit UI (Business Mode pages, ML Lab pages, help)
 11. main()

Security note: uploaded files are read from memory (bytes) only. Nothing a customer
uploads is ever written to disk, executed, or used as a filesystem path.
"""
from __future__ import annotations

import codecs
import csv
import hashlib
import io
import json
import logging
import math
import re
import time
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import product as iter_product
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sklearn
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:  # optional dependency
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except Exception:  # pragma: no cover - depends on environment
    lgb = None
    HAS_LIGHTGBM = False


# =============================================================================
# === SECTION 1: Configuration, logging, utilities
# =============================================================================
APP_NAME = "RetailIQ"
APP_TAGLINE = "Retail Sales Intelligence & Forecasting Platform"
APP_VERSION = "1.1.0"  # bump when feature definitions change (invalidates saved artifacts)

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"

MAX_UPLOAD_MB = 200  # keep in sync with .streamlit/config.toml [server] maxUploadSize
MAX_ROWS = 2_000_000
MAX_PARSED_MB = 2000  # safety limit on the ESTIMATED in-memory size of the parsed table (not a guarantee, see README)
CSV_CHUNK_ROWS = 100_000
MAX_COLS = 200
SEED = 42
KAGGLE_H = 16  # Kaggle test horizon: 2017-08-16 .. 2017-08-31

LOG = logging.getLogger("retailiq")


def setup_logging() -> None:
    """Configure structured logging once. Never log customer cell contents - counts only."""
    if LOG.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    LOG.propagate = False


class UploadError(Exception):
    """Raised with a user-friendly message when an uploaded file cannot be accepted."""


class InsufficientDataError(Exception):
    """Raised when there is not enough history for the requested analysis."""


# ----- allow-listed artifact locations (the ONLY files the app ever writes) -----
_ALLOWED_ARTIFACTS = {
    "models": {"kaggle_final_model.joblib"},
    "reports": {"ml_lab_results.joblib", "ml_lab_summary.json"},
    "processed": {"kaggle_forecast_next16.csv", "kaggle_eda.joblib"},
}


def artifact_path(kind: str, filename: str, create_dir: bool = False) -> Path:
    """Return an allow-listed artifact path. Customer-supplied names can never reach this."""
    if kind not in _ALLOWED_ARTIFACTS or filename not in _ALLOWED_ARTIFACTS[kind]:
        raise ValueError("Artifact location is not allowed.")
    folder = (ARTIFACT_DIR / kind).resolve()
    if ARTIFACT_DIR.resolve() not in folder.parents:
        raise ValueError("Artifact location is not allowed.")
    if create_dir:
        folder.mkdir(parents=True, exist_ok=True)
    return folder / filename


# ----- formatting helpers -----
def fmt_num(x, decimals: int = 0) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{decimals}f}"


def fmt_compact(x, symbol: str = "") -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    ax = abs(x)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if ax >= limit:
            return f"{symbol}{x / limit:,.2f}{suffix}"
    return f"{symbol}{x:,.2f}" if ax < 100 and x != int(x) else f"{symbol}{x:,.0f}"


def fmt_pct(x, decimals: int = 1) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{decimals}f}%"


def md_escape(text) -> str:
    """Escape Markdown/LaTeX control characters in user-supplied text before display."""
    return re.sub(r"([\\`*_{}\[\]()#+!|>~$<])", r"\\\1", str(text))


def sanitize_display_name(name: Optional[str]) -> str:
    """File names are for DISPLAY only. They are never used as filesystem paths."""
    base = re.split(r"[\\/]", name or "upload.csv")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base)[:80]
    return cleaned or "upload.csv"


def sanitize_csv_cell(value):
    """Neutralise spreadsheet formula injection for text written to downloadable CSVs."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def sanitize_df_for_export(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]) and not pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].map(sanitize_csv_cell)
    return out


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return sanitize_df_for_export(df).to_csv(index=False).encode("utf-8")


# =============================================================================
# === SECTION 2: Metrics
# =============================================================================
# MAE   = mean(|y - p|)                      same units as sales
# RMSE  = sqrt(mean((y - p)^2))              penalises large misses
# WAPE  = sum|y - p| / sum|y| * 100          weighted absolute % error; stable when many
#                                            individual values are zero (unlike MAPE)
# RMSLE = sqrt(mean((log1p(p) - log1p(y))^2))  relative error; used by the Kaggle competition.
#         log1p is undefined below -1 and meaningless for negative sales, so:
#           * predictions below 0 are clipped to 0 for RMSLE only (they are counted and reported);
#           * if ANY actual value is negative, RMSLE is returned as NaN (not silently altered).
# Bias% = (sum p - sum y) / sum|y| * 100     positive = over-forecasting
def _pair(y_true, y_pred):
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape.")
    ok = np.isfinite(y) & np.isfinite(p)
    return y[ok], p[ok]


def mae(y_true, y_pred) -> float:
    y, p = _pair(y_true, y_pred)
    return float(np.mean(np.abs(y - p))) if y.size else float("nan")


def rmse(y_true, y_pred) -> float:
    y, p = _pair(y_true, y_pred)
    return float(np.sqrt(np.mean((y - p) ** 2))) if y.size else float("nan")


def wape(y_true, y_pred) -> float:
    y, p = _pair(y_true, y_pred)
    denom = np.sum(np.abs(y))
    return float(np.sum(np.abs(y - p)) / denom * 100.0) if y.size and denom > 0 else float("nan")


def rmsle(y_true, y_pred) -> float:
    y, p = _pair(y_true, y_pred)
    if not y.size or np.any(y < 0):
        return float("nan")
    p = np.clip(p, 0, None)
    return float(np.sqrt(np.mean((np.log1p(p) - np.log1p(y)) ** 2)))


def bias_pct(y_true, y_pred) -> float:
    y, p = _pair(y_true, y_pred)
    denom = np.sum(np.abs(y))
    return float((np.sum(p) - np.sum(y)) / denom * 100.0) if y.size and denom > 0 else float("nan")


def compute_metrics(y_true, y_pred) -> dict:
    y, p = _pair(y_true, y_pred)
    return {
        "MAE": mae(y, p),
        "RMSE": rmse(y, p),
        "WAPE_%": wape(y, p),
        "RMSLE": rmsle(y, p),
        "Bias_%": bias_pct(y, p),
        "n": int(y.size),
        "n_negative_pred": int(np.sum(p < 0)),
    }


# =============================================================================
# === SECTION 3: CSV upload validation (in memory only)
# =============================================================================
_MAGIC_SIGNATURES = (
    (b"PK\x03\x04", "an Excel (.xlsx) or ZIP file - please use 'Save as CSV' in Excel"),
    (b"\xd0\xcf\x11\xe0", "an old Excel (.xls) file - please use 'Save as CSV' in Excel"),
    (b"%PDF", "a PDF document"),
    (b"MZ", "a Windows program file"),
    (b"\x7fELF", "an executable program file"),
    (b"\x89PNG", "an image"),
    (b"GIF8", "an image"),
    (b"\xff\xd8\xff", "an image"),
)


def _decodes_cleanly(raw: bytes, enc: str, block: int = 1 << 20) -> bool:
    """True if `raw` decodes without errors. Decodes block by block, so no full-size text copy is made."""
    dec = codecs.getincrementaldecoder(enc)(errors="strict")
    view = memoryview(raw)
    try:
        for i in range(0, len(raw), block):
            dec.decode(view[i:i + block], final=False)
        dec.decode(b"", final=True)
    except UnicodeDecodeError:
        return False
    return True


def detect_encoding(raw: bytes) -> str:
    """Pick a text encoding that decodes the whole file without errors."""
    if raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        return "utf-16"
    if b"\x00" in raw[:8192]:
        raise UploadError("This file contains binary data and is not a text CSV file.")
    for enc in ("utf-8-sig", "cp1252"):
        if _decodes_cleanly(raw, enc):
            return enc
    return "latin-1"  # always decodes


def detect_delimiter(sample_text: str) -> str:
    lines = [ln for ln in sample_text.splitlines() if ln.strip()][:20]
    if not lines:
        raise UploadError("The file has no readable text lines.")
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines), delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        counts = {d: lines[0].count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def _read_csv_chunked(raw: bytes, kwargs: dict, max_rows: int, chunk_rows: int, max_parsed_mb: float, skip_bad: bool) -> tuple[pd.DataFrame, int]:
    """Read in chunks, aborting (not truncating) when the row or estimated-memory limit is crossed."""
    chunks, total_rows, total_bytes = [], 0, 0
    reader = pd.read_csv(io.BytesIO(raw), chunksize=chunk_rows, on_bad_lines="skip" if skip_bad else "error", **kwargs)
    for chunk in reader:
        total_rows += len(chunk)
        if total_rows > max_rows:
            raise UploadError(f"The file has more than {max_rows:,} rows, which is above this app's limit. "
                              "Please upload a shorter date range; nothing was cut off.")
        total_bytes += int(chunk.memory_usage(deep=True).sum())
        if total_bytes > max_parsed_mb * 1024 * 1024:
            raise UploadError(f"After about {total_rows:,} rows the parsed table would exceed the app's memory safety limit "
                              f"({max_parsed_mb:g} MB). Please upload fewer rows or columns; nothing was cut off.")
        chunks.append(chunk)
    if not chunks:
        raise UploadError("The file has a header but no data rows.")
    return (chunks[0] if len(chunks) == 1 else pd.concat(chunks, ignore_index=True)), len(chunks)


def validate_and_read_csv(
    raw: Optional[bytes],
    filename: str,
    max_mb: float = MAX_UPLOAD_MB,
    max_rows: int = MAX_ROWS,
    max_cols: int = MAX_COLS,
    chunk_rows: int = CSV_CHUNK_ROWS,
    max_parsed_mb: float = MAX_PARSED_MB,
) -> tuple[pd.DataFrame, dict]:
    """Validate an uploaded file and parse it into a DataFrame (everything stays in memory).

    All cells are read as text (dtype=str) so nothing is guessed or silently converted
    before the user has confirmed which column means what.
    The file is parsed in chunks. Parsing stops with an error as soon as the row limit or the estimated
    memory limit is exceeded - data is NEVER silently truncated. Note: the size/row/memory limits are
    safeguards; they do not guarantee that the host has enough memory for every accepted file.
    Raises UploadError with a friendly message on any problem.
    """
    display_name = sanitize_display_name(filename)
    if raw is None or len(raw) == 0:
        raise UploadError("The uploaded file is empty. Please choose a CSV file that contains data.")
    if len(raw) > max_mb * 1024 * 1024:
        raise UploadError(
            f"The file is {len(raw) / 1024 / 1024:.1f} MB; the limit is {max_mb:g} MB. "
            "Please upload a smaller date range or fewer columns."
        )
    if not display_name.lower().endswith(".csv"):
        raise UploadError("Only .csv files are accepted. In Excel use File > Save As > CSV (Comma delimited).")
    for magic, kind in _MAGIC_SIGNATURES:
        if raw.startswith(magic):
            raise UploadError(f"This file looks like {kind}, not a CSV text file.")

    encoding = detect_encoding(raw)
    delimiter = detect_delimiter(raw[:100_000].decode(encoding, errors="replace"))
    warnings_list: list[str] = []
    read_kwargs = dict(sep=delimiter, encoding=encoding, dtype=str, skip_blank_lines=True)
    skipped_note = None
    try:
        df, n_chunks = _read_csv_chunked(raw, read_kwargs, max_rows, chunk_rows, max_parsed_mb, skip_bad=False)
    except pd.errors.EmptyDataError:
        raise UploadError("No readable table was found in the file.") from None
    except pd.errors.ParserError:
        try:
            df, n_chunks = _read_csv_chunked(raw, read_kwargs, max_rows, chunk_rows, max_parsed_mb, skip_bad=True)
            approx_lines = max(raw.count(b"\n") + (0 if raw.endswith(b"\n") else 1) - 1, 0)
            n_skipped = max(approx_lines - len(df), 0)
            skipped_note = (f"About {n_skipped:,} line(s) had the wrong number of fields and were SKIPPED while reading (approximate count). "
                            "Please check the original file." if n_skipped else
                            "Some lines had the wrong number of fields and were skipped while reading. Please check the original file.")
        except UploadError:
            raise
        except Exception:
            raise UploadError("The file could not be parsed as a CSV table. Please check its format.") from None
    except UploadError:
        raise
    except MemoryError:
        raise UploadError("The file is too large to process in the available memory. Try a smaller date range or fewer columns.") from None
    except Exception:
        raise UploadError("The file could not be read as a CSV. Please check that it is a valid CSV file.") from None
    if skipped_note:
        warnings_list.append(skipped_note)

    if df.shape[1] == 0 or df.shape[0] == 0:
        raise UploadError("The file has a header but no data rows." if df.shape[1] else "The file has no columns.")
    if df.shape[1] > max_cols:
        raise UploadError(f"The file has {df.shape[1]} columns; the limit is {max_cols}.")

    new_cols, seen = [], {}
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"unnamed_{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
            warnings_list.append("Duplicate column names were found and renamed.")
        else:
            seen[name] = 0
        new_cols.append(name)
    df.columns = new_cols

    n_before = len(df)
    df = df.dropna(how="all").reset_index(drop=True)
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        warnings_list.append(f"{len(empty_cols)} completely empty column(s) were ignored.")
        df = df.drop(columns=empty_cols)
    if len(df) < n_before:
        warnings_list.append(f"{n_before - len(df)} completely empty row(s) were ignored.")
    if df.empty:
        raise UploadError("After removing empty rows and columns, no data remained.")

    info = {
        "display_name": display_name,
        "size_mb": len(raw) / 1024 / 1024,
        "encoding": encoding,
        "delimiter": {"\t": "tab"}.get(delimiter, delimiter),
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "chunks": n_chunks,
        "parsed_mb_estimate": float(df.memory_usage(deep=True).sum()) / 1024 / 1024,
        "warnings": sorted(set(warnings_list)),
        "digest": hashlib.sha256(raw).hexdigest(),
    }
    LOG.info("Upload accepted: %d rows, %d cols, %.1f MB", info["n_rows"], info["n_cols"], info["size_mb"])
    return df, info


# =============================================================================
# === SECTION 4: Column detection, mapping, cleaning, quality report
# =============================================================================
# Standard fields the app understands. "strong" synonyms score 1.0, "weak" 0.7.
FIELD_SPECS: dict[str, dict] = {
    "date": {
        "label": "Date", "kind": "date",
        "strong": ["date", "order_date", "sales_date", "sale_date", "transaction_date", "invoice_date",
                   "bill_date", "purchase_date", "day", "txn_date", "order_dt"],
        "weak": ["time", "timestamp", "datetime", "period"],
    },
    "sales": {
        "label": "Sales amount", "kind": "numeric",
        "strong": ["sales", "revenue", "total_sales", "amount", "sales_amount", "net_sales", "total_amount",
                   "line_total", "turnover", "sale_amount", "total_revenue", "gross_sales"],
        "weak": ["total", "value", "sale", "income"],
    },
    "quantity": {
        "label": "Quantity (units)", "kind": "numeric",
        "strong": ["quantity", "qty", "units_sold", "quantity_sold", "units", "qty_sold", "pieces", "no_of_units"],
        "weak": ["count", "volume", "nos"],
    },
    "price": {
        "label": "Unit price", "kind": "numeric",
        "strong": ["price", "unit_price", "selling_price", "item_price", "rate", "mrp", "price_per_unit"],
        "weak": ["cost_price"],
    },
    "product": {
        "label": "Product", "kind": "text",
        "strong": ["product", "product_name", "item", "sku", "item_name", "product_id", "item_id", "product_code",
                   "item_description", "article"],
        "weak": ["description", "material", "name", "goods"],
    },
    "category": {
        "label": "Category", "kind": "text",
        "strong": ["category", "product_category", "product_family", "family", "item_category", "department",
                   "product_group", "segment"],
        "weak": ["type", "group", "class"],
    },
    "store": {
        "label": "Store / branch", "kind": "text",
        "strong": ["store", "store_id", "store_nbr", "shop", "branch", "outlet", "store_name", "shop_id",
                   "branch_name", "branch_id"],
        "weak": ["location", "city", "region"],
    },
    "promotion": {
        "label": "Promotion", "kind": "promo",
        "strong": ["promotion", "promo", "discount_flag", "onpromotion", "on_promotion", "is_promo",
                   "promotion_flag", "promo_flag"],
        "weak": ["offer", "on_offer", "discounted"],
    },
    "transaction_id": {
        "label": "Transaction / invoice ID", "kind": "id",
        "strong": ["transaction_id", "order_id", "invoice_no", "invoice_number", "bill_no", "receipt_no",
                   "invoice_id", "txn_id", "order_no", "bill_number", "receipt_id", "transaction_no"],
        "weak": ["invoice", "receipt", "order", "bill"],
    },
}
INVENTORY_HINTS = ("stock", "inventory", "on_hand", "onhand", "reorder", "in_stock", "stock_level", "reorder_level")
_BOOL_TRUE = {"1", "true", "t", "yes", "y", "on", "promo", "promotion"}
_BOOL_FALSE = {"0", "false", "f", "no", "n", "off", "none", "nil", ""}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def to_numeric_safe(s: pd.Series) -> pd.Series:
    """Parse numbers that may contain currency symbols, thousands separators or (negatives)."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_numeric(s, errors="coerce").astype("float64")
    t = s.astype("string").str.strip()
    t = t.str.replace(r"(?i)(?<![a-z])(rs\.?|inr|usd|eur)(?![a-z])", "", regex=True)
    t = t.str.replace(r"[\s$€£₹¥]", "", regex=True)
    non_null = t.dropna()
    if len(non_null) and non_null.str.match(r"^-?\d+,\d{1,2}$").mean() > 0.5:
        t = t.str.replace(",", ".", regex=False)  # decimal-comma file (e.g. 12,50)
    else:
        t = t.str.replace(",", "", regex=False)
    t = t.str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(t, errors="coerce").astype("float64")


_DATE_PARTS = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})$")


def parse_dates(s: pd.Series, mode: str = "auto") -> tuple[pd.Series, dict]:
    """Parse dates robustly. mode: 'auto' | 'day_first' | 'month_first'.

    Returns (datetime64 series normalised to midnight, info). Values outside 1990-2100 are
    treated as invalid (typical for Excel placeholder dates such as 1900-01-01).
    """
    t = s.astype("string").str.strip()
    t = t.where(t.notna() & (t != ""), pd.NA)
    non_null = t.dropna()
    info = {"ambiguous": False, "dayfirst": False, "mode": mode, "mixed_formats": False}
    if mode == "day_first":
        dayfirst = True
    elif mode == "month_first":
        dayfirst = False
    else:
        parts = non_null.head(5000).str.extract(_DATE_PARTS)
        a, b = pd.to_numeric(parts[0], errors="coerce"), pd.to_numeric(parts[1], errors="coerce")
        matched = int(parts[0].notna().sum())
        a_gt, b_gt = bool((a > 12).any()), bool((b > 12).any())
        if matched == 0:
            dayfirst = False
        elif a_gt and not b_gt:
            dayfirst = True
        elif b_gt and not a_gt:
            dayfirst = False
        elif a_gt and b_gt:
            dayfirst, info["mixed_formats"] = False, True
        else:
            dayfirst, info["ambiguous"] = False, True
    info["dayfirst"] = dayfirst
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = pd.to_datetime(t, errors="coerce", dayfirst=dayfirst)
        if len(non_null) and out.notna().sum() < 0.95 * len(non_null):
            try:
                alt = pd.to_datetime(t, errors="coerce", dayfirst=dayfirst, format="mixed")
                if alt.notna().sum() > out.notna().sum():
                    out = alt
            except Exception:
                pass
        if not pd.api.types.is_datetime64_any_dtype(out):
            out = pd.to_datetime(t, errors="coerce", utc=True)
        if getattr(out.dt, "tz", None) is not None:
            out = out.dt.tz_localize(None)
    out = out.dt.normalize()
    bad_range = out.notna() & ((out < pd.Timestamp("1990-01-01")) | (out > pd.Timestamp("2100-12-31")))
    info["out_of_range"] = int(bad_range.sum())
    out = out.mask(bad_range)
    return out, info


def _promo_to_bool(s: pd.Series) -> tuple[pd.Series, float]:
    """Interpret a promotion column as True/False. Returns (bool series with NA, share interpretable)."""
    t = s.astype("string").str.strip().str.lower()
    num = to_numeric_safe(s)
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[t.isin(_BOOL_TRUE)] = True
    out[t.isin(_BOOL_FALSE)] = False
    numeric_mask = num.notna() & out.isna()
    out[numeric_mask & (num > 0)] = True
    out[numeric_mask & (num <= 0)] = False
    n_nonnull = int(s.notna().sum())
    return out, (float(out.notna().sum()) / n_nonnull if n_nonnull else 0.0)


def _name_score(norm: str, spec: dict) -> float:
    strong, weak = spec["strong"], spec["weak"]
    if norm in strong:
        return 1.0
    if norm in weak:
        return 0.7
    tokens = set(norm.split("_"))
    best = 0.0
    for syn in strong:
        syn_tokens = set(syn.split("_"))
        if syn_tokens and syn_tokens <= tokens:
            best = max(best, 0.8)
        elif len(syn) >= 4 and (syn in norm or (len(norm) >= 4 and norm in syn)):
            best = max(best, 0.55)
    for syn in weak:
        if syn in tokens:
            best = max(best, 0.5)
    return best


def detect_columns(df: pd.DataFrame) -> dict:
    """Guess which column plays which role. Always returns suggestions - never decisions.

    Result: {field: {"column", "score", "confidence", "uncertain", "alternatives"}, "_inventory": [...]}
    """
    cols = list(df.columns)
    norms = {c: _norm(c) for c in cols}
    sample = df if len(df) <= 2000 else df.sample(2000, random_state=SEED)
    num_rate, date_rate, uniq_ratio, promo_rate = {}, {}, {}, {}
    for c in cols:
        s = sample[c]
        nn = s.dropna()
        n = max(len(nn), 1)
        num_rate[c] = float(to_numeric_safe(s).notna().sum()) / n
        uniq_ratio[c] = float(nn.nunique()) / n
        promo_rate[c] = _promo_to_bool(s)[1]
        looks_datey = len(nn) > 0 and (
            nn.astype(str).str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() > 0.5
            or nn.astype(str).str.contains(r"\d.*[A-Za-z]{3}|[A-Za-z]{3}.*\d", regex=True).mean() > 0.8
        )
        if looks_datey:
            parsed, _ = parse_dates(s)
            date_rate[c] = float(parsed.notna().sum()) / n
        else:
            date_rate[c] = 0.0

    candidates: list[tuple[float, str, str]] = []
    for field_name, spec in FIELD_SPECS.items():
        for c in cols:
            score = _name_score(norms[c], spec)
            kind = spec["kind"]
            if kind == "date":
                if date_rate[c] < 0.5:
                    score *= 0.3
                elif score == 0 and date_rate[c] >= 0.9:
                    score = 0.55  # content-based guess only
                elif score > 0 and date_rate[c] >= 0.9:
                    score = min(1.0, score + 0.05)
            elif kind == "numeric":
                if num_rate[c] < 0.5:
                    score *= 0.3
            elif kind == "promo":
                if promo_rate[c] < 0.8:
                    score *= 0.3
            elif kind == "text" and field_name in ("category", "store") and uniq_ratio[c] > 0.5:
                score *= 0.6
            if score >= 0.3:
                candidates.append((score, field_name, c))
    candidates.sort(key=lambda t: (-t[0], t[1], t[2]))

    chosen: dict[str, tuple[float, str]] = {}
    used: set[str] = set()
    for score, f_name, c in candidates:
        if f_name not in chosen and c not in used:
            chosen[f_name] = (score, c)
            used.add(c)

    result: dict = {}
    for f_name in FIELD_SPECS:
        if f_name in chosen:
            score, c = chosen[f_name]
            alts = [(sc, cc) for sc, ff, cc in candidates if ff == f_name and cc != c and cc not in used]
            runner_up = max([a[0] for a in alts], default=0.0)
            result[f_name] = {
                "column": c,
                "score": round(score, 2),
                "confidence": "high" if score >= 0.9 else "medium" if score >= 0.6 else "low",
                "uncertain": score < 0.6 or runner_up >= score - 0.15,
                "alternatives": [cc for _, cc in sorted(alts, reverse=True)[:3]],
            }
        else:
            result[f_name] = {"column": None, "score": 0.0, "confidence": "none", "uncertain": False, "alternatives": []}
    result["_inventory"] = [c for c in cols if any(h in norms[c] for h in INVENTORY_HINTS)]
    return result


def validate_mapping(df: pd.DataFrame, mapping: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a user-confirmed mapping {field: column or None}."""
    errors, warns = [], []
    chosen = {f: c for f, c in mapping.items() if c and f in FIELD_SPECS}
    for f, c in chosen.items():
        if c not in df.columns:
            errors.append(f"The column chosen for '{FIELD_SPECS[f]['label']}' does not exist in the file.")
    used: dict[str, str] = {}
    for f, c in chosen.items():
        if c in used:
            errors.append(
                f"The column '{c}' is used for both '{FIELD_SPECS[used[c]]['label']}' and "
                f"'{FIELD_SPECS[f]['label']}'. Each column can have only one meaning."
            )
        used[c] = f
    has_measure = bool(chosen.get("sales") or chosen.get("quantity"))
    if not has_measure:
        errors.append("Please map at least a Sales amount column or a Quantity column, so there is something to analyse.")
    if not chosen.get("date"):
        warns.append("No date column is mapped, so trends and forecasting will not be available (descriptive analysis only).")
    if chosen.get("price") and not chosen.get("sales") and not chosen.get("quantity"):
        errors.append("A price column alone is not enough. Please also map Quantity (to calculate revenue) or Sales amount.")
    return errors, warns


@dataclass
class Prepared:
    """Cleaned, standardised customer data plus everything we learned while preparing it."""
    df: pd.DataFrame
    mapping: dict
    info: dict = field(default_factory=dict)


def prepare_data(
    raw: pd.DataFrame,
    mapping: dict,
    date_mode: str = "auto",
    drop_exact_duplicates: bool = False,
    exclude_negative: bool = False,
) -> Prepared:
    """Convert the raw text table into a standardised, typed table using documented, reversible rules.

    Rules (nothing is deleted without being counted and reported in info['cleaning_log']):
      * Rows whose date cannot be parsed are excluded from time analysis (needed for any trend).
      * Missing / unparseable numbers become missing (NaN) - NEVER zero. Sums skip them.
      * Negative values are KEPT by default (they may be returns/refunds) unless the user opts to exclude them.
      * Exact duplicate rows are KEPT by default (repeat purchases can look identical) unless the user opts in.
      * Unusual (outlier) values are only flagged, never removed.
    """
    chosen = {f: c for f, c in mapping.items() if c and f in FIELD_SPECS}
    log: list[dict] = []
    warns: list[str] = []
    std = pd.DataFrame(index=raw.index)
    std["source_row"] = raw.index.to_numpy() + 2  # +1 header, +1 for 1-based numbering

    info: dict = {"date_info": {}, "has_date": "date" in chosen, "inventory_columns": mapping.get("_inventory", [])}

    for f_name in ("product", "category", "store", "transaction_id"):
        if f_name in chosen:
            t = raw[chosen[f_name]].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
            std[f_name] = t.where(t.notna() & (t != ""), pd.NA)
            n_missing = int(std[f_name].isna().sum())
            if n_missing:
                warns.append(f"{n_missing:,} row(s) have an empty {FIELD_SPECS[f_name]['label']}; they are grouped as 'Unknown' in charts.")
    for f_name in ("sales", "quantity", "price"):
        if f_name in chosen:
            parsed = to_numeric_safe(raw[chosen[f_name]])
            bad = int((parsed.isna() & raw[chosen[f_name]].notna()).sum())
            if bad:
                log.append({"step": f"Parse {FIELD_SPECS[f_name]['label']}", "rows_affected": bad,
                            "action": "Treated as missing (not zero)", "detail": "Value could not be read as a number."})
            std[f_name] = parsed

    if "promotion" in chosen:
        promo, share = _promo_to_bool(raw[chosen["promotion"]])
        if share >= 0.8:
            std["promotion"] = promo
        else:
            warns.append("The promotion column could not be interpreted as yes/no or 0/1, so promotion analysis is hidden.")

    # revenue derivation (only when it is valid)
    info["sales_derived"] = False
    if "sales" not in std.columns and "quantity" in std.columns and "price" in std.columns:
        q, p = std["quantity"], std["price"]
        usable = float((q.notna() & p.notna()).mean())
        if usable >= 0.9 and (p.dropna() >= 0).all():
            std["sales"] = q * p
            info["sales_derived"] = True
            log.append({"step": "Calculate revenue", "rows_affected": int((q.notna() & p.notna()).sum()),
                        "action": "Sales = Quantity x Unit price",
                        "detail": "Assumes the mapped price column is the price of ONE unit."})
        else:
            warns.append("Revenue was NOT calculated: quantity and price are not both valid for at least 90% of rows (or price has negative values).")
    elif {"sales", "quantity", "price"} <= set(std.columns):
        q, p, s_ = std["quantity"], std["price"], std["sales"]
        ok = (q > 0) & (p > 0) & (s_ > 0)
        if ok.sum() >= 20:
            ratio = (s_[ok] / (q[ok] * p[ok])).clip(0, 10)
            info["sales_consistency"] = float(((ratio > 0.95) & (ratio < 1.05)).mean())
            if info["sales_consistency"] < 0.5:
                warns.append("Sales amount is not close to Quantity x Price for most rows; the Sales column is used as given.")

    n_start = len(std)
    # dates
    if "date" in chosen:
        parsed, dinfo = parse_dates(raw[chosen["date"]], mode=date_mode)
        info["date_info"] = dinfo
        std["date"] = parsed
        invalid = int(std["date"].isna().sum())
        info["invalid_dates"] = invalid
        info["out_of_range_dates"] = dinfo.get("out_of_range", 0)
        if dinfo.get("ambiguous"):
            warns.append("Dates such as 03/04/2024 can mean 3 April or 4 March. They were read month-first; "
                         "choose 'Day first' under Date format if that is wrong.")
        if dinfo.get("mixed_formats"):
            warns.append("The date column seems to contain both day-first and month-first values. Please check the dates.")
        if invalid:
            log.append({"step": "Dates", "rows_affected": invalid, "action": "Rows excluded",
                        "detail": "Date missing, unreadable, or outside 1990-2100; a trend needs a valid date."})
            std = std[std["date"].notna()]
        today = pd.Timestamp.today().normalize()
        info["future_dates"] = int((std["date"] > today).sum()) if "date" in std else 0
        if info["future_dates"]:
            warns.append(f"{info['future_dates']:,} row(s) have dates in the future. They are kept - please check them.")
    else:
        info["invalid_dates"] = 0

    if exclude_negative:
        neg_mask = pd.Series(False, index=std.index)
        for m in ("sales", "quantity"):
            if m in std:
                neg_mask |= std[m] < 0
        if int(neg_mask.sum()):
            log.append({"step": "Negative values", "rows_affected": int(neg_mask.sum()), "action": "Rows excluded (your choice)",
                        "detail": "Rows with negative sales/quantity (possible returns) were removed."})
            std = std[~neg_mask]
    if drop_exact_duplicates:
        cols_no_row = [c for c in std.columns if c != "source_row"]
        dup = std.duplicated(subset=cols_no_row, keep="first")
        if int(dup.sum()):
            log.append({"step": "Exact duplicates", "rows_affected": int(dup.sum()), "action": "Rows removed (your choice)",
                        "detail": "Identical in every mapped column; first copy kept."})
            std = std[~dup]

    std = std.reset_index(drop=True)
    info["rows_in"], info["rows_out"] = n_start, int(len(std))
    info["measures"] = [m for m in ("sales", "quantity") if m in std and std[m].notna().any()]
    info["has_measure"] = bool(info["measures"])
    info["primary_measure"] = info["measures"][0] if info["measures"] else None

    # flag (never remove) unusual values
    outliers = pd.DataFrame()
    pm = info["primary_measure"]
    if pm:
        vals = std[pm]
        pos = vals[vals > 0]
        if len(pos) >= 20:
            q1, q3 = pos.quantile(0.25), pos.quantile(0.75)
            upper = q3 + 3.0 * (q3 - q1)
            flagged = std[vals > upper] if upper > 0 else std.iloc[0:0]
            info["outlier_threshold"] = float(upper)
            info["n_outliers"] = int(len(flagged))
            outliers = flagged.sort_values(pm, ascending=False).head(20)
        info["n_negative"] = int((vals < 0).sum())
        info["n_zero"] = int((vals == 0).sum())
        info["n_missing_measure"] = int(vals.isna().sum())
    info["outliers_df"] = outliers
    info["cleaning_log"] = log
    info["warnings"] = warns
    info["dataset"] = classify_dataset(std, info)
    LOG.info("Prepared data: %d -> %d rows; measures=%s", n_start, len(std), info["measures"])
    return Prepared(df=std, mapping=mapping, info=info)


def classify_dataset(std: pd.DataFrame, info: dict) -> dict:
    """Decide what kind of file this is and what it can support."""
    inv = info.get("inventory_columns", [])
    if not info.get("has_measure"):
        if inv:
            return {"kind": "inventory", "label": "Product inventory data", "can_forecast": False,
                    "explanation": "This file looks like stock / inventory levels without sales figures. "
                                   "Sales forecasting needs sales or quantity sold per date."}
        return {"kind": "unknown", "label": "Unknown", "can_forecast": False,
                "explanation": "No sales or quantity column was mapped."}
    if "date" not in std.columns:
        return {"kind": "no_date", "label": "Sales data without dates", "can_forecast": False,
                "explanation": "There is no date column, so trends, seasonality and forecasts cannot be calculated. "
                               "Product, category and store summaries are still available."}
    note = " Stock/inventory columns were found but are not used for forecasting." if inv else ""
    if "transaction_id" in std.columns:
        return {"kind": "transaction", "label": "Transaction-level data", "can_forecast": True,
                "explanation": "One row per transaction (line)." + note}
    dims = [c for c in ("date", "product", "store") if c in std.columns]
    n_keys = std.groupby(dims, dropna=False).ngroups if len(std) else 0
    ratio = len(std) / n_keys if n_keys else 1.0
    if ratio <= 1.02:
        return {"kind": "daily_aggregated", "label": "Daily aggregated sales", "can_forecast": True,
                "explanation": "One row per " + " / ".join(dims) + "." + note}
    return {"kind": "transaction", "label": "Transaction-level data", "can_forecast": True,
            "explanation": "Several rows share the same " + " / ".join(dims) + ", so each row is treated as a transaction line." + note}


def infer_column_type(s: pd.Series) -> str:
    nn = s.dropna()
    if nn.empty:
        return "empty"
    sample = nn if len(nn) <= 1000 else nn.sample(1000, random_state=SEED)
    if to_numeric_safe(sample).notna().mean() > 0.95:
        return "number"
    if sample.astype(str).str.contains(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}", regex=True).mean() > 0.8:
        return "date"
    return "text"


def quality_report(raw: pd.DataFrame, prep: Prepared) -> dict:
    """Assemble every figure shown on the Data Quality page from actual data."""
    info = prep.info
    missing = pd.DataFrame({
        "Column": raw.columns,
        "Detected type": [infer_column_type(raw[c]) for c in raw.columns],
        "Missing": [int(raw[c].isna().sum()) for c in raw.columns],
    })
    missing["Missing %"] = (missing["Missing"] / max(len(raw), 1) * 100).round(2)
    return {
        "rows": len(raw), "cols": raw.shape[1], "rows_after_cleaning": info["rows_out"],
        "column_table": missing,
        "duplicate_rows": int(raw.duplicated().sum()),
        "invalid_dates": info.get("invalid_dates", 0),
        "out_of_range_dates": info.get("out_of_range_dates", 0),
        "negative": info.get("n_negative"), "zero": info.get("n_zero"), "missing_measure": info.get("n_missing_measure"),
        "outliers": info.get("n_outliers"), "outlier_threshold": info.get("outlier_threshold"),
        "cleaning_log": info["cleaning_log"], "warnings": info["warnings"],
    }


# =============================================================================
# === SECTION 5: Business analytics (KPIs, aggregations, recommendations)
# =============================================================================
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def measure_label(measure: str) -> tuple[str, str]:
    """(display name, unit description) for a measure column."""
    if measure == "sales":
        return "Sales amount", "currency units as recorded in your file"
    return "Units sold", "units"


def daily_totals(df: pd.DataFrame, measure: str, fill_gaps: bool = True) -> pd.Series:
    """Total of `measure` per calendar day. Days with no records are shown as 0 (documented assumption)."""
    if df.empty or "date" not in df.columns or measure not in df.columns:
        return pd.Series(dtype=float, name=measure)
    s = df.groupby("date")[measure].sum(min_count=1).fillna(0.0)
    if fill_gaps and len(s):
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="D"), fill_value=0.0)
    s.index.name = "date"
    s.name = measure
    return s.astype(float)


def resample_totals(daily: pd.Series, freq: str) -> pd.Series:
    """freq: 'D', 'W' (weeks ending Sunday) or 'M' (calendar months)."""
    if freq == "D" or daily.empty:
        return daily
    rule = {"W": "W-SUN", "M": "MS"}[freq]
    return daily.resample(rule).sum()


def period_growth(daily: pd.Series, days: int = 28) -> Optional[dict]:
    """Compare the latest `days` with the previous `days` (and with the same weeks a year earlier if available)."""
    n = len(daily)
    if n < 2 * days:
        return None
    cur = float(daily.iloc[-days:].sum())
    prev = float(daily.iloc[-2 * days:-days].sum())
    out = {
        "days": days, "current": cur, "previous": prev,
        "growth_pct": (cur - prev) / prev * 100 if prev > 0 else float("nan"),
        "current_range": (daily.index[-days], daily.index[-1]),
        "previous_range": (daily.index[-2 * days], daily.index[-days - 1]),
        "yoy_pct": None,
    }
    if n >= 364 + days:  # 364 days = 52 whole weeks, so weekdays line up
        ly = float(daily.iloc[-364 - days:-364].sum())
        if ly > 0:
            out["yoy_pct"] = (cur - ly) / ly * 100
            out["last_year"] = ly
    return out


def top_table(df: pd.DataFrame, col: str, measure: str, n: int = 10, ascending: bool = False) -> pd.DataFrame:
    if col not in df.columns or measure not in df.columns or df.empty:
        return pd.DataFrame(columns=[col, measure, "Share %"])
    g = df.assign(**{col: df[col].astype("string").fillna("Unknown")}).groupby(col)[measure].sum(min_count=1).dropna()
    total = g.sum()
    g = g.sort_values(ascending=ascending).head(n)
    out = g.reset_index()
    out["Share %"] = (out[measure] / total * 100).round(2) if total else np.nan
    out[col] = out[col].astype(object)
    return out


def weekday_pattern(daily: pd.Series) -> Optional[pd.DataFrame]:
    if len(daily) < 28:
        return None
    t = daily.groupby(daily.index.dayofweek).agg(["mean", "count"])
    t.index = [WEEKDAYS[i] for i in t.index]
    overall = daily.mean()
    out = t.reset_index().rename(columns={"index": "Weekday", "mean": "Average per day", "count": "Days observed"})
    out["Index vs average (100 = typical day)"] = (out["Average per day"] / overall * 100).round(1) if overall > 0 else np.nan
    return out


def monthly_table(daily: pd.Series) -> pd.DataFrame:
    """Monthly totals with a flag for months fully covered by the data."""
    if daily.empty:
        return pd.DataFrame(columns=["month", "total", "complete"])
    m = daily.resample("MS").sum().rename("total").reset_index()
    m.columns = ["month", "total"]
    first, last = daily.index.min(), daily.index.max()
    m["complete"] = [(mo >= first) and ((mo + pd.offsets.MonthEnd(0)) <= last) for mo in m["month"]]
    return m


def promo_comparison(df: pd.DataFrame, measure: str) -> Optional[pd.DataFrame]:
    if "promotion" not in df.columns or measure not in df.columns:
        return None
    d = df.dropna(subset=["promotion", measure])
    if d.empty or d["promotion"].nunique() < 2:
        return None
    g = d.assign(promo=d["promotion"].astype(bool)).groupby("promo")[measure].agg(["count", "mean", "sum"]).reset_index()
    g["promo"] = g["promo"].map({True: "On promotion", False: "No promotion"})
    return g.rename(columns={"promo": "Group", "count": "Records", "mean": "Average per record", "sum": "Total"})


def apply_filters(df: pd.DataFrame, flt: dict) -> pd.DataFrame:
    out = df
    rng = flt.get("date_range")
    if rng and "date" in out.columns:
        out = out[(out["date"] >= pd.Timestamp(rng[0])) & (out["date"] <= pd.Timestamp(rng[1]))]
    for col, key in (("store", "stores"), ("category", "categories"), ("product", "products")):
        sel = flt.get(key)
        if sel and col in out.columns:
            out = out[out[col].isin(sel)]
    return out


def compute_kpis(df: pd.DataFrame, info: dict, symbol: str = "") -> list[dict]:
    """Only KPIs that the data genuinely supports."""
    kpis: list[dict] = []
    has_date = "date" in df.columns
    if "sales" in df.columns and df["sales"].notna().any():
        label = "Total revenue (derived)" if info.get("sales_derived") else "Total sales amount"
        kpis.append({"label": label, "value": fmt_compact(df["sales"].sum(), symbol),
                     "help": "Sum of the sales amount in the selected period (net of any negative rows). Units: as recorded in your file."})
    if "quantity" in df.columns and df["quantity"].notna().any():
        kpis.append({"label": "Units sold", "value": fmt_compact(df["quantity"].sum()), "help": "Sum of the quantity column."})
    if "transaction_id" in df.columns:
        n_tx = int(df["transaction_id"].nunique())
        kpis.append({"label": "Transactions", "value": fmt_num(n_tx), "help": "Number of distinct transaction/invoice IDs."})
        if "sales" in df.columns and n_tx and info.get("dataset", {}).get("kind") == "transaction":
            kpis.append({"label": "Average order value", "value": fmt_compact(df["sales"].sum() / n_tx, symbol),
                         "help": "Total sales divided by distinct transaction IDs. Correct only if each ID appears with all its lines."})
    if "product" in df.columns:
        kpis.append({"label": "Unique products", "value": fmt_num(int(df["product"].nunique())), "help": "Distinct product values."})
    if has_date:
        kpis.append({"label": "Active selling days", "value": fmt_num(int(df["date"].nunique())),
                     "help": "Days that have at least one record."})
    m = info.get("primary_measure")
    if m and "product" in df.columns:
        t = top_table(df, "product", m, n=1)
        if len(t):
            kpis.append({"label": "Best-selling product", "value": str(t.iloc[0, 0])[:28],
                         "help": f"Highest total {measure_label(m)[0].lower()} in the selected period."})
    if m and "category" in df.columns:
        t = top_table(df, "category", m, n=1)
        if len(t):
            kpis.append({"label": "Top category", "value": str(t.iloc[0, 0])[:28], "help": "Highest total in the selected period."})
    return kpis


def _window_sum(df: pd.DataFrame, by: str, measure: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    w = df[(df["date"] >= start) & (df["date"] <= end)]
    return w.groupby(by)[measure].agg(total="sum", records="count")


def generate_recommendations(df: pd.DataFrame, measure: str, symbol: str = "") -> list[dict]:
    """Data-supported observations. Each item states its evidence; nothing here needs data we do not have."""
    recs: list[dict] = []
    if df.empty or measure not in df.columns:
        return recs
    label, _ = measure_label(measure)
    has_date = "date" in df.columns
    daily = daily_totals(df, measure) if has_date else pd.Series(dtype=float)
    total = float(df[measure].sum())

    if "product" in df.columns and total > 0:
        t = df.assign(product=df["product"].astype("string").fillna("Unknown")).groupby("product")[measure].sum().sort_values(ascending=False)
        t = t[t > 0]
        share = t.cumsum() / t.sum()
        n80 = int((share < 0.8).sum() + 1)
        top5 = t.head(5)
        ev = top5.reset_index()
        ev.columns = ["Product", label]
        ev["Share of total %"] = (ev[label] / total * 100).round(1)
        recs.append({
            "kind": "Observation", "title": "Your best sellers",
            "text": f"The top 5 products give {top5.sum() / total * 100:.0f}% of all {label.lower()}. "
                    f"{n80} of your {len(t):,} selling products account for 80% of the total.",
            "evidence": ev})
    if "category" in df.columns and total > 0:
        c = top_table(df, "category", measure, n=3)
        if len(c):
            recs.append({"kind": "Observation", "title": "Strongest categories",
                         "text": f"'{c.iloc[0, 0]}' is the top category with {c.iloc[0]['Share %']:.0f}% of the total.",
                         "evidence": c})

    if has_date and len(daily) >= 56 and "product" in df.columns:
        end = daily.index.max()
        cur_s, cur_e = end - pd.Timedelta(days=27), end
        prv_s, prv_e = end - pd.Timedelta(days=55), end - pd.Timedelta(days=28)
        cur = _window_sum(df, "product", measure, cur_s, cur_e)
        prv = _window_sum(df, "product", measure, prv_s, prv_e)
        both = prv.join(cur, lsuffix="_prev", rsuffix="_cur", how="left").fillna(0)
        both = both[(both["total_prev"] > 0) & (both["records_prev"] >= 5)]
        if len(both):
            both["change_%"] = (both["total_cur"] - both["total_prev"]) / both["total_prev"] * 100
            both["change_abs"] = both["total_cur"] - both["total_prev"]
            cap = (f"Compared {cur_s:%d %b %Y}-{cur_e:%d %b %Y} with {prv_s:%d %b %Y}-{prv_e:%d %b %Y}. "
                   "Seasonal events or one-off bulk orders can also explain changes.")
            dec = both[both["change_%"] <= -30].sort_values("change_abs").head(5)
            if len(dec):
                ev = dec.reset_index()[["product", "total_prev", "total_cur", "change_%"]]
                ev.columns = ["Product", "Previous 28 days", "Latest 28 days", "Change %"]
                ev["Change %"] = ev["Change %"].round(1)
                recs.append({"kind": "Observation", "title": "Products with declining sales",
                             "text": f"{len(both[both['change_%'] <= -30]):,} product(s) fell by 30% or more. " + cap, "evidence": ev})
            inc = both[both["change_%"] >= 50].sort_values("change_abs", ascending=False).head(5)
            if len(inc):
                ev = inc.reset_index()[["product", "total_prev", "total_cur", "change_%"]]
                ev.columns = ["Product", "Previous 28 days", "Latest 28 days", "Change %"]
                ev["Change %"] = ev["Change %"].round(1)
                recs.append({"kind": "Suggestion", "title": "Rising products - worth a stock check",
                             "text": "These products sold much more recently. Your file has no stock data, so we cannot tell "
                                     "whether you have enough - please check your shelves/stock records. " + cap, "evidence": ev})

    if has_date and "product" in df.columns and len(daily) >= 90:
        end = daily.index.max()
        cutoff = end - pd.Timedelta(days=30)
        last_sale = df[df[measure] > 0].groupby("product")["date"].max()
        total_by_p = df.groupby("product")[measure].sum()
        stale = last_sale[last_sale < cutoff].index
        stale = [p for p in stale if total_by_p.get(p, 0) > 0]
        if stale:
            ev = pd.DataFrame({"Product": stale, "Last sale date": last_sale[stale].dt.date.values,
                               f"Total {label.lower()} before": total_by_p[stale].values}).sort_values(
                f"Total {label.lower()} before", ascending=False).head(10)
            recs.append({"kind": "Observation", "title": "Possible slow-moving products",
                         "text": f"{len(stale):,} product(s) sold earlier in your data but have no sale in the last 30 days "
                                 f"(up to {end:%d %b %Y}). They may be discontinued, out of stock, seasonal or slow - "
                                 "the file cannot tell which.", "evidence": ev})

    wd = weekday_pattern(daily) if has_date else None
    if wd is not None and wd["Average per day"].sum() > 0:
        hi, lo = wd.loc[wd["Average per day"].idxmax()], wd.loc[wd["Average per day"].idxmin()]
        recs.append({"kind": "Observation", "title": "Busiest and quietest days of the week",
                     "text": f"{hi['Weekday']} is your busiest day ({hi['Index vs average (100 = typical day)']:.0f} vs 100 for a typical day); "
                             f"{lo['Weekday']} is the quietest ({lo['Index vs average (100 = typical day)']:.0f}).",
                     "evidence": wd})
        recs.append({"kind": "Suggestion", "title": "Plan stock and staff around busy days",
                     "text": f"Consider making sure popular items are stocked before {hi['Weekday']}s and keeping extra staff available that day.",
                     "evidence": None})

    if has_date:
        mt = monthly_table(daily)
        complete = mt[mt["complete"]]
        if len(complete) >= 12:
            by_month = complete.groupby(complete["month"].dt.month)["total"].mean()
            pk, lw = int(by_month.idxmax()), int(by_month.idxmin())
            names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            recs.append({"kind": "Observation", "title": "Seasonal pattern",
                         "text": f"Across {len(complete)} complete months, {names[pk - 1]} is on average the strongest month and "
                                 f"{names[lw - 1]} the weakest.", "evidence": by_month.rename("Average monthly total").reset_index()})
        else:
            recs.append({"kind": "Observation", "title": "Seasonality cannot be judged yet",
                         "text": f"Only {len(complete)} complete month(s) of history. At least 12 are needed to describe a yearly pattern.",
                         "evidence": None})

    if has_date and len(daily) >= 35:
        # typical level = median of the same weekday over the previous 4 weeks (needs all 4 weeks)
        arr = np.vstack([daily.shift(7 * k).to_numpy() for k in (1, 2, 3, 4)])
        base = pd.Series(np.where(np.isnan(arr).any(axis=0), np.nan, np.median(arr, axis=0)), index=daily.index)
        ratio = (daily / base).replace([np.inf, -np.inf], np.nan)
        unusual = ratio[(base > 0) & ((ratio >= 1.8) | (ratio <= 0.4))].dropna()
        if len(unusual):
            top = unusual.reindex(np.log(unusual).abs().sort_values(ascending=False).index).head(5)
            ev = pd.DataFrame({"Date": top.index.date, label: daily[top.index].round(2).values,
                               "Typical for that weekday": base[top.index].round(2).values,
                               "Ratio": top.round(2).values})
            recs.append({"kind": "Observation", "title": "Unusual days",
                         "text": f"{len(unusual):,} day(s) were far above (1.8x+) or below (0.4x or less) the typical level for the same weekday. "
                                 "Check whether these were holidays, events, closures, data-entry gaps or genuine spikes.",
                         "evidence": ev})
    return recs


def forecast_recommendation(fc: dict) -> Optional[dict]:
    """An 'Estimate' built from a completed forecast (clearly labelled as such)."""
    if not fc or "forecast" not in fc:
        return None
    f, hist = fc["forecast"], fc["history"]
    n = len(f)
    if len(hist) < n:
        return None
    recent = float(hist.iloc[-n:].sum())
    exp = float(f["forecast"].sum())
    chg = (exp - recent) / recent * 100 if recent > 0 else float("nan")
    return {"kind": "Estimate", "title": f"Expected next {n} days",
            "text": f"The model expects about {fmt_compact(exp)} over the next {n} days, compared with {fmt_compact(recent)} in the last {n} days "
                    f"({fmt_pct(chg)}). Reliability: {fc.get('reliability', 'unknown')}. This is an estimate, not a guarantee.",
            "evidence": None}


def build_report_markdown(prep: Prepared, df: pd.DataFrame, kpis: list[dict], recs: list[dict], fc: Optional[dict], display_name: str) -> str:
    """Plain-text (Markdown) summary the user can download. Contains only calculated results."""
    L = [f"# {APP_NAME} business report", "",
         f"Source file: {display_name}", f"Generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", ""]
    if "date" in df.columns and len(df):
        L.append(f"Analysis period: {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    L += [f"Dataset type detected: {prep.info['dataset']['label']}", "", "## Key figures"]
    L += [f"- {k['label']}: {k['value']}" for k in kpis] or ["- (none available)"]
    L += ["", "## Data quality notes"]
    L += [f"- {w}" for w in prep.info["warnings"]] or ["- No warnings."]
    L += [f"- {c['step']}: {c['action']} ({c['rows_affected']:,} rows)" for c in prep.info["cleaning_log"]]
    L += ["", "## Observations and suggestions"]
    for r in recs:
        L.append(f"- [{r['kind']}] {r['title']}: {r['text']}")
    if fc and "forecast" in fc:
        L += ["", "## Forecast", f"- Model: {fc['model']}", f"- Reliability: {fc.get('reliability', 'n/a')}"]
        for w in fc.get("warnings", []):
            L.append(f"- Warning: {w}")
    L += ["", "Limitations: profit, stock-outs, reorder quantities and inventory turnover are not calculated because "
              "cost, stock and lead-time data are not part of this analysis."]
    return "\n".join(L)


# =============================================================================
# === SECTION 6: Forecasting engine (shared by Business Mode and ML Lab)
# =============================================================================
# Design (leakage prevention is built into the structure):
#   * Sales live in a matrix Y[series, day]. Features for target day d are computed ONLY from
#     columns < d of that matrix (lag k reads column d-k with k >= 1; rolling means use the
#     cumulative sum up to d-1). The target column d itself is never read.
#   * Models are trained on log1p(sales); predictions are clipped at 0 (sales cannot be negative).
#   * Multi-day forecasts are RECURSIVE: day d+1's lag features use the model's own prediction for
#     day d. Real future sales are never available (they are NaN in the working matrix).
#   * Validation is chronological, rolling-origin: each fold trains on days <= origin and is scored
#     on the next H days. The final holdout (the last H days of data) is scored once, only for the
#     baseline and the model already chosen on validation folds.
#   * "Known in advance" inputs (calendar, holidays, planned promotions, lagged oil price) are the
#     only non-sales inputs. Promotions for the forecast window are assumed to be planned/known
#     (Kaggle's test.csv provides them); unknown future values are never guessed silently.
LAGS = (1, 7, 14, 21, 28)
ROLL_WINDOWS = (7, 14, 28)
MAX_LAG = 28
BASELINE = "Seasonal naive"


@dataclass
class Panel:
    dates: pd.DatetimeIndex  # observed days followed by H future calendar days
    series: pd.DataFrame  # one row per series; numeric static columns
    Y: np.ndarray  # S x D raw sales; NaN for the future days
    n_obs: int
    day_feats: pd.DataFrame  # D rows, known-in-advance day-level features
    sd_feats: dict  # name -> S x D known-in-advance series/day features
    static_cols: list
    cat_cols: list
    train_day_mask: np.ndarray  # D booleans; False for days that are not real observations
    min_train_days: int = 28
    meta: dict = field(default_factory=dict)

    @property
    def n_series(self) -> int:
        return self.Y.shape[0]

    def feature_names(self) -> list[str]:
        base = [f"lag_{k}" for k in LAGS] + [f"rmean_{w}" for w in ROLL_WINDOWS] + ["rstd_7", "dow_mean_4w", "zero_frac_28"]
        return base + list(self.day_feats.columns) + list(self.sd_feats.keys()) + list(self.static_cols)


def calendar_day_features(dates, seasonal: bool = True) -> pd.DataFrame:
    d = pd.DatetimeIndex(dates)
    f = pd.DataFrame(index=range(len(d)))
    f["dow"] = d.dayofweek.to_numpy()
    f["dom"] = d.day.to_numpy()
    dim = d.days_in_month.to_numpy()
    f["is_payday"] = ((f["dom"] == 15) | (f["dom"] == dim)).astype(int)
    f["days_to_month_end"] = dim - f["dom"]
    if seasonal:
        f["month"] = d.month.to_numpy()
        f["woy"] = d.isocalendar().week.to_numpy().astype(int)
    return f.astype(np.float32)


def to_log_matrix(Y: np.ndarray) -> np.ndarray:
    """log1p of sales with negatives clipped to 0 (NaN stays NaN)."""
    return np.log1p(np.clip(Y, 0, None))


def build_feature_frame(panel: Panel, day_idx, Yl: np.ndarray) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Feature rows for every series on every day in day_idx. Uses ONLY columns < each target day of Yl."""
    day_idx = np.asarray(day_idx, dtype=int)
    if day_idx.size == 0:
        raise ValueError("No target days were requested.")
    if day_idx.min() < MAX_LAG:
        raise ValueError(f"Target days need at least {MAX_LAG} days of earlier history.")
    S, nd = Yl.shape[0], day_idx.size
    hi = int(day_idx.max()) + 1  # columns >= the latest target day are never needed
    filled = np.nan_to_num(Yl[:, :hi], nan=0.0)  # NaN only occurs on days >= target, which are never read
    pad = np.zeros((S, 1))
    cs = np.concatenate([pad, np.cumsum(filled, axis=1)], axis=1)  # cs[:, j] = sum of days < j
    cs2 = np.concatenate([pad, np.cumsum(filled ** 2, axis=1)], axis=1)
    cz = np.concatenate([pad, np.cumsum(filled == 0, axis=1)], axis=1)
    cols: dict[str, np.ndarray] = {}
    for k in LAGS:
        cols[f"lag_{k}"] = Yl[:, day_idx - k]
    for w in ROLL_WINDOWS:
        cols[f"rmean_{w}"] = (cs[:, day_idx] - cs[:, day_idx - w]) / w
    var7 = (cs2[:, day_idx] - cs2[:, day_idx - 7]) / 7 - cols["rmean_7"] ** 2
    cols["rstd_7"] = np.sqrt(np.clip(var7, 0, None))
    cols["dow_mean_4w"] = (cols["lag_7"] + cols["lag_14"] + cols["lag_21"] + cols["lag_28"]) / 4.0
    cols["zero_frac_28"] = (cz[:, day_idx] - cz[:, day_idx - 28]) / 28.0
    data: dict[str, np.ndarray] = {}
    for name in panel.feature_names():
        if name in cols:
            arr = cols[name]
        elif name in panel.day_feats.columns:
            arr = np.broadcast_to(panel.day_feats[name].to_numpy()[day_idx][None, :], (S, nd))
        elif name in panel.sd_feats:
            arr = panel.sd_feats[name][:, day_idx]
        else:
            arr = np.broadcast_to(panel.series[name].to_numpy()[:, None], (S, nd))
        data[name] = np.ascontiguousarray(arr, dtype=np.float32).ravel()
    X = pd.DataFrame(data)
    X = X.fillna(0.0)
    return X, np.repeat(np.arange(S), nd), np.tile(day_idx, S)


def make_training_set(panel: Panel, Yl: np.ndarray, first_day: int, last_day: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Training rows for target days in [first_day, last_day] (teacher-forced, actual lags)."""
    days = [d for d in range(max(first_day, MAX_LAG), last_day + 1) if panel.train_day_mask[d]]
    if not days:
        raise InsufficientDataError("No usable training days in the requested window.")
    X, sid, did = build_feature_frame(panel, days, Yl)
    y = Yl[sid, did]
    ok = np.isfinite(y)
    return X[ok].reset_index(drop=True), y[ok].astype(np.float32)


def _ridge_pipeline(feature_cols: list[str], cat_cols: list[str], alpha: float, seed: int) -> Pipeline:
    cats = [c for c in cat_cols if c in feature_cols]
    nums = [c for c in feature_cols if c not in cats]
    pre = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore"), cats), ("num", StandardScaler(), nums)],
        sparse_threshold=0.3,
    )
    return Pipeline([("pre", pre), ("ridge", Ridge(alpha=alpha, random_state=seed))])


def available_ml_models() -> list[str]:
    names = ["Ridge", "Random Forest", "HistGradientBoosting"]
    if HAS_LIGHTGBM:
        names.append("LightGBM")
    return names


def make_model(name: str, panel: Panel, n_rows: int, seed: int = SEED):
    """Fixed, documented hyper-parameters (no tuning is performed, so nothing can leak from a holdout)."""
    big = n_rows >= 100_000
    if name == "Ridge":
        return _ridge_pipeline(panel.feature_names(), panel.cat_cols, alpha=10.0, seed=seed)
    if name == "Random Forest":
        return RandomForestRegressor(
            n_estimators=40 if big else 200, max_depth=12 if big else 10, min_samples_leaf=50 if big else 3,
            max_features=0.5, max_samples=0.15 if big else None, n_jobs=-1, random_state=seed)
    if name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(
            max_iter=250 if big else 150, learning_rate=0.08, max_leaf_nodes=31,
            min_samples_leaf=100 if big else 10, l2_regularization=1.0,
            early_stopping=False,  # internal early stopping would use a RANDOM split - not allowed for time series
            random_state=seed)
    if name == "LightGBM" and HAS_LIGHTGBM:
        return lgb.LGBMRegressor(
            n_estimators=400 if big else 150, learning_rate=0.05, num_leaves=63 if big else 15,
            min_child_samples=100 if big else 5, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=seed, n_jobs=-1, verbose=-1)
    raise ValueError(f"Unknown model: {name}")


def predict_log(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(np.asarray(model.predict(X), dtype=float), 0.0, None)


def recursive_forecast(model, panel: Panel, Yl: np.ndarray, origin: int, H: int) -> np.ndarray:
    """Forecast days origin+1..origin+H. Anything after `origin` in Yl is erased first (no look-ahead)."""
    if origin + H >= Yl.shape[1]:
        raise ValueError("The panel has no calendar rows for the requested forecast window.")
    Yw = Yl.copy()
    Yw[:, origin + 1:] = np.nan
    names = panel.feature_names()
    for h in range(1, H + 1):
        d = origin + h
        X, _, _ = build_feature_frame(panel, [d], Yw)
        Yw[:, d] = predict_log(model, X[names])  # prediction feeds the next step's lags
    return np.expm1(Yw[:, origin + 1:origin + H + 1])


def seasonal_naive_forecast(Y_raw: np.ndarray, origin: int, H: int) -> np.ndarray:
    """Baseline: the value from the same weekday in the latest fully observed week (never uses data after origin)."""
    out = np.zeros((Y_raw.shape[0], H))
    for h in range(1, H + 1):
        src = origin + h - 7 * math.ceil(h / 7)
        if src < 0:
            raise InsufficientDataError("Not enough history for the seasonal naive baseline.")
        out[:, h - 1] = np.clip(np.nan_to_num(Y_raw[:, src]), 0, None)
    return out


def plan_splits(n_obs: int, H: int, n_folds: int, min_train_days: int) -> Optional[dict]:
    """Chronological plan: [train ... | val fold 1 | ... | val fold k | final holdout], each window H days."""
    hold_origin = n_obs - 1 - H
    origins = [hold_origin - H * (n_folds - k) for k in range(n_folds)]
    if origins[0] - MAX_LAG + 1 < min_train_days:
        return None
    return {"hold_origin": hold_origin, "fold_origins": origins, "n_folds": n_folds, "H": H}


def window_metrics(actual: np.ndarray, pred: np.ndarray, day_mask: np.ndarray) -> dict:
    return compute_metrics(actual[:, day_mask], pred[:, day_mask])


def horizon_metrics(actual: np.ndarray, pred: np.ndarray, day_mask: np.ndarray) -> pd.DataFrame:
    rows = []
    for h in range(actual.shape[1]):
        if day_mask[h]:
            m = compute_metrics(actual[:, h], pred[:, h])
            rows.append({"horizon_day": h + 1, "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE_%": m["WAPE_%"], "RMSLE": m["RMSLE"]})
    return pd.DataFrame(rows)


def permutation_importance_table(model, X: pd.DataFrame, y: np.ndarray, seed: int = SEED, max_rows: int = 20000) -> pd.DataFrame:
    """Increase in squared error (log scale) when one feature is shuffled. Labelled as sampled when subsampled."""
    if len(X) > max_rows:
        idx = np.random.default_rng(seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y[idx]
    r = permutation_importance(model, X, y, scoring="neg_mean_squared_error", n_repeats=3, random_state=seed, n_jobs=1)
    out = pd.DataFrame({"feature": X.columns, "importance": r.importances_mean, "std": r.importances_std})
    out.attrs["rows_used"] = int(len(X))
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


def _fit_range(panel: Panel, Yl: np.ndarray, name: str, first_day: int, last_day: int, seed: int):
    """Fit on ALL usable target days in [first_day, last_day] (no sub-sampling, no sliding window)."""
    X, y = make_training_set(panel, Yl, first_day, last_day)
    model = make_model(name, panel, len(y), seed)
    t0 = time.time()
    model.fit(X, y)
    return model, len(y), time.time() - t0


def _fit_at_origin(panel: Panel, Yl: np.ndarray, name: str, origin: int, seed: int):
    return _fit_range(panel, Yl, name, MAX_LAG, origin, seed)


def run_comparison(
    panel: Panel,
    H: int,
    model_names: list[str],
    selection_metric: str = "RMSLE",
    n_folds: int = 2,
    progress: Optional[Callable[[float, str], None]] = None,
    seed: int = SEED,
    with_importance: bool = True,
) -> dict:
    """Full leakage-conscious workflow: validate -> select -> holdout -> refit on all data -> forecast."""
    t_start = time.time()
    Yl = to_log_matrix(panel.Y)
    plan = None
    for nf in range(n_folds, 0, -1):
        plan = plan_splits(panel.n_obs, H, nf, panel.min_train_days)
        if plan:
            break
    if plan is None:
        raise InsufficientDataError("Not enough history to hold out validation and test windows.")
    origins, hold_origin = plan["fold_origins"], plan["hold_origin"]
    ml_names = [m for m in model_names if m != BASELINE]
    total_steps = len(ml_names) * len(origins) + 3
    done = [0]

    def tick(msg: str):
        done[0] += 1
        if progress:
            progress(min(done[0] / total_steps, 1.0), msg)

    val_rows, h_rows, errors = [], [], {}
    fold_models: dict = {}
    for fi, o in enumerate(origins):
        win = slice(o + 1, o + H + 1)
        actual, mask = panel.Y[:, win], panel.train_day_mask[win]
        preds = {BASELINE: seasonal_naive_forecast(panel.Y, o, H)}
        fit_secs = {BASELINE: 0.0}
        for name in ml_names:
            if name in errors:
                continue
            if progress:
                progress(min(done[0] / total_steps, 1.0), f"Fold {fi + 1}/{len(origins)}: training {name}...")
            try:
                model, n_rows, secs = _fit_at_origin(panel, Yl, name, o, seed)
                preds[name] = recursive_forecast(model, panel, Yl, o, H)
                fit_secs[name] = secs
                if fi == len(origins) - 1:
                    fold_models[name] = model
            except Exception as exc:  # keep going with the remaining models
                errors[name] = f"{type(exc).__name__}: {exc}"
                LOG.exception("Model %s failed", name)
            tick(f"Fold {fi + 1}: {name} done")
        for name, p in preds.items():
            m = window_metrics(actual, p, mask)
            val_rows.append({"model": name, "fold": fi + 1, "val_start": panel.dates[o + 1], "val_end": panel.dates[o + H],
                             "fit_seconds": fit_secs.get(name, 0.0), **m})
            hm = horizon_metrics(actual, p, mask)
            hm["model"], hm["fold"] = name, fi + 1
            h_rows.append(hm)

    val_table = pd.DataFrame(val_rows)
    ok_models = [m for m, c in val_table.groupby("model").size().items() if c == len(origins)]
    val_table = val_table[val_table["model"].isin(ok_models)]
    metric_cols = ["MAE", "RMSE", "WAPE_%", "RMSLE", "Bias_%"]
    val_summary = val_table.groupby("model")[metric_cols + ["fit_seconds"]].mean().reset_index()
    sel_col = selection_metric if val_summary[selection_metric].notna().any() else "MAE"
    selected = str(val_summary.sort_values(sel_col).iloc[0]["model"])
    val_by_h = pd.concat(h_rows).query("model in @ok_models").groupby(["model", "horizon_day"], as_index=False)[
        ["MAE", "RMSE", "WAPE_%", "RMSLE"]].mean()

    # ---- final holdout: scored ONCE, only for the baseline and the already-selected model ----
    if progress:
        progress(min(done[0] / total_steps, 1.0), f"Holdout: fitting {selected}...")
    win = slice(hold_origin + 1, hold_origin + H + 1)
    h_actual, h_mask = panel.Y[:, win], panel.train_day_mask[win]
    h_base = seasonal_naive_forecast(panel.Y, hold_origin, H)
    train_perf, hold_model = None, None
    if selected == BASELINE:
        h_sel = h_base
    else:
        hold_model, n_rows, _ = _fit_at_origin(panel, Yl, selected, hold_origin, seed)
        h_sel = recursive_forecast(hold_model, panel, Yl, hold_origin, H)
        Xt, yt = make_training_set(panel, Yl, hold_origin - 27, hold_origin)
        train_perf = compute_metrics(np.expm1(yt), np.expm1(predict_log(hold_model, Xt)))
        train_perf["note"] = "In-sample, one-step-ahead (actual lags), last 28 training days"
        train_perf["n_train_rows_total"] = int(n_rows)
    tick("Holdout scored")
    hold_rows = [{"model": BASELINE, **window_metrics(h_actual, h_base, h_mask)}]
    if selected != BASELINE:
        hold_rows.append({"model": selected, **window_metrics(h_actual, h_sel, h_mask)})
    hold_table = pd.DataFrame(hold_rows)
    hold_by_h = pd.concat([
        horizon_metrics(h_actual, h_base, h_mask).assign(model=BASELINE),
        horizon_metrics(h_actual, h_sel, h_mask).assign(model=selected)]).drop_duplicates(["model", "horizon_day"])

    importance = None
    if with_importance and selected in fold_models:
        o_last = origins[-1]
        Xv, yv = make_training_set(panel, Yl, o_last + 1, o_last + H)
        importance = permutation_importance_table(fold_models[selected], Xv, yv, seed)
        importance.attrs["source"] = "validation fold %d (model trained only on earlier days)" % len(origins)
    tick("Importance computed")

    # ---- production fit on ALL observed data and forecast beyond it ----
    n_obs = panel.n_obs
    final_model, future = None, None
    if panel.Y.shape[1] >= n_obs + H:
        if selected == BASELINE:
            future = seasonal_naive_forecast(panel.Y, n_obs - 1, H)
        else:
            if progress:
                progress(min(done[0] / total_steps, 1.0), f"Final fit of {selected} on all data...")
            final_model, n_rows_final, _ = _fit_at_origin(panel, Yl, selected, n_obs - 1, seed)
            future = recursive_forecast(final_model, panel, Yl, n_obs - 1, H)
    tick("Final forecast ready")

    d = panel.dates
    return {
        "plan": {
            "train_start": d[MAX_LAG], "train_end_for_final": d[n_obs - 1],
            "fold_windows": [(d[o + 1], d[o + H]) for o in origins],
            "holdout_window": (d[hold_origin + 1], d[hold_origin + H]),
            "holdout_train_end": d[hold_origin], "H": H, "n_folds": len(origins),
        },
        "val_table": val_table, "val_summary": val_summary, "val_by_horizon": val_by_h,
        "selected": selected, "selection_metric": sel_col, "errors": errors,
        "holdout_table": hold_table, "holdout_by_horizon": hold_by_h,
        "holdout_arrays": {"actual": h_actual, "selected": h_sel, "baseline": h_base, "mask": h_mask,
                           "dates": list(d[hold_origin + 1:hold_origin + H + 1])},
        "train_perf": train_perf, "importance": importance,
        "final_model": final_model, "future": future,
        "feature_cols": panel.feature_names(), "n_features": len(panel.feature_names()),
        "n_series": panel.n_series, "seconds": time.time() - t_start,
    }


# ---------------------------------------------------------------------------
# Configurable chronological train / validation / test splits (used by the ML Lab)
#   |<---- train ---->|<-- validation -->|<--- test --->|     (calendar days, in time order)
#   * Splits are contiguous, ordered and never overlap; nothing is shuffled.
#   * Every model is fitted on the TRAIN split only and scored on the validation split (model selection).
#   * Only the baseline and the already-selected model are then scored on the TEST split. For that final
#     test the selected model is refitted on train + validation (both strictly earlier than test).
#   * Preprocessing (scaling / one-hot encoding in Ridge) is fitted inside each model fit, i.e. only on the
#     rows that model was trained on.
#   * Long validation/test periods are scored walk-forward: consecutive, non-overlapping windows of up to
#     H days; each window is forecast recursively from the last day before it (history known at that time),
#     without refitting inside the window.
# ---------------------------------------------------------------------------
DEFAULT_SPLIT = (80, 10, 10)


def validate_split_percentages(train_pct, val_pct, test_pct) -> tuple[bool, str]:
    vals = (train_pct, val_pct, test_pct)
    try:
        vals = tuple(float(v) for v in vals)
    except (TypeError, ValueError):
        return False, "Enter all three percentages as numbers."
    if not all(np.isfinite(v) for v in vals):
        return False, "Enter all three percentages as numbers."
    if any(v <= 0 for v in vals):
        return False, "Each split must be greater than 0%."
    total = sum(vals)
    if abs(total - 100.0) > 1e-9:
        return False, f"The three percentages add up to {total:g}%, but they must total exactly 100%."
    if vals[0] < 40:
        return False, "Training needs at least 40% of the history."
    if vals[1] < 5 or vals[2] < 5:
        return False, "Validation and test each need at least 5%."
    return True, "ok"


def plan_fraction_splits(n_obs: int, pcts, min_train_days: int, warmup: int = MAX_LAG) -> dict:
    """Split the n_obs calendar days chronologically. Raises ValueError (bad percentages) or InsufficientDataError."""
    ok, msg = validate_split_percentages(*pcts)
    if not ok:
        raise ValueError(msg)
    n_val = int(round(n_obs * pcts[1] / 100.0))
    n_test = int(round(n_obs * pcts[2] / 100.0))
    n_train = n_obs - n_val - n_test
    if n_val < 7 or n_test < 7:
        raise InsufficientDataError(f"With {n_obs} days, a {pcts[1]:g}% / {pcts[2]:g}% split leaves only {n_val} validation and {n_test} test days; "
                                    "each needs at least 7. Use larger percentages or more data.")
    if n_train - warmup < min_train_days:
        raise InsufficientDataError(f"The training split has {n_train} days, of which the first {warmup} are only history for lag features, "
                                    f"leaving {max(n_train - warmup, 0)} target days; at least {min_train_days} are required. Increase the training share.")
    return {"pcts": tuple(float(x) for x in pcts), "n_obs": n_obs, "warmup": warmup,
            "train": (0, n_train - 1), "val": (n_train, n_train + n_val - 1), "test": (n_train + n_val, n_obs - 1)}


def split_table(panel: Panel, plan: dict) -> pd.DataFrame:
    """Date range and row count of each split (rows = series-days actually present in the data)."""
    rows = []
    S = panel.n_series
    for name, note in (("train", f"Models are fitted here (first {plan['warmup']} days only supply lag history)"),
                       ("val", "Model comparison and selection"), ("test", "Final, one-time scoring of baseline + selected model")):
        a, b = plan[name]
        obs = int(panel.train_day_mask[a:b + 1].sum())
        targets = int(panel.train_day_mask[max(a, plan["warmup"]):b + 1].sum()) if name == "train" else obs
        rows.append({"Split": name.capitalize() if name != "val" else "Validation", "Share %": plan["pcts"][("train", "val", "test").index(name)],
                     "Start": panel.dates[a].date(), "End": panel.dates[b].date(), "Calendar days": b - a + 1,
                     "Rows": obs * S, "Target rows": targets * S, "Purpose": note})
    return pd.DataFrame(rows)


def walk_forward(predict_fn: Callable[[int, int], np.ndarray], seg_start: int, seg_end: int, H: int, n_series: int) -> tuple[np.ndarray, np.ndarray]:
    """Predict [seg_start, seg_end] in consecutive non-overlapping windows of <= H days.
    predict_fn(origin, h) must forecast days origin+1..origin+h using only information up to `origin`."""
    n = seg_end - seg_start + 1
    pred, hz = np.zeros((n_series, n)), np.zeros(n, dtype=int)
    for ws in range(seg_start, seg_end + 1, H):
        we = min(ws + H - 1, seg_end)
        h = we - ws + 1
        pred[:, ws - seg_start:we - seg_start + 1] = predict_fn(ws - 1, h)
        hz[ws - seg_start:we - seg_start + 1] = np.arange(1, h + 1)
    return pred, hz


def _segment_scores(actual: np.ndarray, pred: np.ndarray, hz: np.ndarray, day_mask: np.ndarray) -> tuple[dict, pd.DataFrame]:
    overall = compute_metrics(actual[:, day_mask], pred[:, day_mask])
    rows = []
    for h in sorted(set(hz.tolist())):
        sel = (hz == h) & day_mask
        if sel.any():
            m = compute_metrics(actual[:, sel], pred[:, sel])
            rows.append({"horizon_day": h, "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE_%": m["WAPE_%"], "RMSLE": m["RMSLE"]})
    return overall, pd.DataFrame(rows)


def run_split_comparison(
    panel: Panel,
    H: int,
    model_names: list[str],
    pcts=DEFAULT_SPLIT,
    selection_metric: str = "RMSLE",
    progress: Optional[Callable[[float, str], None]] = None,
    seed: int = SEED,
    with_importance: bool = True,
) -> dict:
    """Train on the train split, select on validation, score the test split once, then fit on all data for the forecast."""
    t_start = time.time()
    Yl = to_log_matrix(panel.Y)
    plan = plan_fraction_splits(panel.n_obs, pcts, panel.min_train_days)
    S = panel.n_series
    (tr_a, tr_b), (v_a, v_b), (t_a, t_b) = plan["train"], plan["val"], plan["test"]
    ml_names = [m for m in model_names if m != BASELINE]
    total_steps, done = len(ml_names) + 4, [0]

    def tick(msg: str):
        done[0] += 1
        if progress:
            progress(min(done[0] / total_steps, 1.0), msg)

    v_actual, v_mask = panel.Y[:, v_a:v_b + 1], panel.train_day_mask[v_a:v_b + 1]
    val_preds = {BASELINE: walk_forward(lambda o, h: seasonal_naive_forecast(panel.Y, o, h), v_a, v_b, H, S)}
    fit_info = {BASELINE: (0.0, 0)}
    val_models: dict = {}
    errors: dict = {}
    for name in ml_names:
        if progress:
            progress(min(done[0] / total_steps, 1.0), f"Training {name} on the train split...")
        try:
            model, n_rows, secs = _fit_range(panel, Yl, name, plan["warmup"], tr_b, seed)
            val_preds[name] = walk_forward(lambda o, h: recursive_forecast(model, panel, Yl, o, h), v_a, v_b, H, S)
            fit_info[name] = (secs, n_rows)
            val_models[name] = model
        except Exception as exc:  # keep going with the remaining models
            errors[name] = f"{type(exc).__name__}: {exc}"
            LOG.exception("Model %s failed", name)
        tick(f"{name} validated")

    val_rows, h_rows = [], []
    for name, (pred, hz) in val_preds.items():
        overall, byh = _segment_scores(v_actual, pred, hz, v_mask)
        val_rows.append({"model": name, "fold": 1, "val_start": panel.dates[v_a], "val_end": panel.dates[v_b],
                         "fit_seconds": fit_info[name][0], "train_rows": fit_info[name][1], **overall})
        h_rows.append(byh.assign(model=name))
    val_table = pd.DataFrame(val_rows)
    metric_cols = ["MAE", "RMSE", "WAPE_%", "RMSLE", "Bias_%"]
    val_summary = val_table.groupby("model")[metric_cols + ["fit_seconds"]].mean().reset_index()
    sel_col = selection_metric if val_summary[selection_metric].notna().any() else "MAE"
    selected = str(val_summary.sort_values(sel_col).iloc[0]["model"])
    val_by_h = pd.concat(h_rows, ignore_index=True)[["model", "horizon_day", "MAE", "RMSE", "WAPE_%", "RMSLE"]]

    # ---- test split: scored ONCE, only for the baseline and the already-selected model ----
    if progress:
        progress(min(done[0] / total_steps, 1.0), f"Test: refitting {selected} on train + validation...")
    t_actual, t_mask = panel.Y[:, t_a:t_b + 1], panel.train_day_mask[t_a:t_b + 1]
    base_pred, hz_t = walk_forward(lambda o, h: seasonal_naive_forecast(panel.Y, o, h), t_a, t_b, H, S)
    train_perf, test_model = None, None
    if selected == BASELINE:
        sel_pred = base_pred
    else:
        test_model, n_rows_t, _ = _fit_range(panel, Yl, selected, plan["warmup"], v_b, seed)
        sel_pred, _ = walk_forward(lambda o, h: recursive_forecast(test_model, panel, Yl, o, h), t_a, t_b, H, S)
        Xt, yt = make_training_set(panel, Yl, tr_b - 27, tr_b)
        train_perf = compute_metrics(np.expm1(yt), np.expm1(predict_log(val_models[selected], Xt)))
        train_perf["note"] = "In-sample, one-step-ahead (actual lags), last 28 days of the train split"
        train_perf["n_train_rows_total"] = int(fit_info[selected][1])
    t_rows, th_rows = [], []
    scored = [(BASELINE, base_pred)] + ([(selected, sel_pred)] if selected != BASELINE else [])
    for name, pred in scored:
        overall, byh = _segment_scores(t_actual, pred, hz_t, t_mask)
        t_rows.append({"model": name, **overall})
        th_rows.append(byh.assign(model=name))
    test_table = pd.DataFrame(t_rows)
    test_by_h = pd.concat(th_rows, ignore_index=True)[["model", "horizon_day", "MAE", "RMSE", "WAPE_%", "RMSLE"]]
    tick("Test split scored")

    importance = None
    if with_importance and selected in val_models:
        Xv, yv = make_training_set(panel, Yl, v_a, v_b)
        importance = permutation_importance_table(val_models[selected], Xv, yv, seed)
        importance.attrs["source"] = "the validation split (model fitted only on the train split)"
    tick("Importance computed")

    # ---- production fit on ALL observed data (after all evaluation is finished) ----
    n_obs = panel.n_obs
    final_model, future = None, None
    if panel.Y.shape[1] >= n_obs + H:
        if selected == BASELINE:
            future = seasonal_naive_forecast(panel.Y, n_obs - 1, H)
        else:
            if progress:
                progress(min(done[0] / total_steps, 1.0), f"Final fit of {selected} on all data...")
            final_model, _, _ = _fit_range(panel, Yl, selected, plan["warmup"], n_obs - 1, seed)
            future = recursive_forecast(final_model, panel, Yl, n_obs - 1, H)
    tick("Final forecast ready")

    d = panel.dates
    return {
        "plan": plan, "split_table": split_table(panel, plan), "H": H,
        "val_table": val_table, "val_summary": val_summary, "val_by_horizon": val_by_h,
        "selected": selected, "selection_metric": sel_col, "errors": errors,
        "test_table": test_table, "test_by_horizon": test_by_h,
        "test_arrays": {"actual": t_actual, "selected": sel_pred, "baseline": base_pred, "mask": t_mask, "horizon": hz_t,
                        "dates": list(d[t_a:t_b + 1])},
        "train_perf": train_perf, "importance": importance, "final_model": final_model, "future": future,
        "feature_cols": panel.feature_names(), "n_features": len(panel.feature_names()), "n_series": S,
        "seconds": time.time() - t_start,
    }


# =============================================================================
# === SECTION 7: Business-mode forecasting (customer data; trained in memory only)
# =============================================================================
def forecast_readiness(n_days: int, H: int) -> dict:
    """How much can honestly be done with `n_days` of daily history and a horizon of H days?"""
    need2, need1 = 56 + 3 * H, 56 + 2 * H
    if n_days < 28:
        return {"level": "none", "folds": 0, "need_days": need1,
                "reason": f"Only {n_days} days of history. At least 28 days are needed even for a simple forecast."}
    if n_days >= need1:
        return {"level": "ml", "folds": 2 if n_days >= need2 else 1, "need_days": need1,
                "reason": "Enough history for model comparison with chronological validation."}
    return {"level": "baseline", "folds": 0, "need_days": need1,
            "reason": f"{n_days} days of history is enough only for a simple weekly-pattern forecast. "
                      f"Model comparison with validation needs about {need1} days for a {H}-day horizon."}


def build_customer_panel(daily: pd.Series, H: int) -> Panel:
    n = len(daily)
    dates = pd.date_range(daily.index[0], periods=n + H, freq="D")
    Y = np.full((1, n + H), np.nan)
    Y[0, :n] = daily.to_numpy(dtype=float)
    seasonal = n >= 365  # month / week-of-year need >= 1 year, otherwise they just memorise the trend
    day_feats = calendar_day_features(dates, seasonal=seasonal)
    cats = ["dow"] + (["month"] if seasonal else [])
    return Panel(dates=dates, series=pd.DataFrame({"series_id": [0]}), Y=Y, n_obs=n, day_feats=day_feats, sd_feats={},
                 static_cols=[], cat_cols=cats, train_day_mask=np.concatenate([np.ones(n, bool), np.zeros(H, bool)]),
                 min_train_days=28, meta={"seasonal_calendar": seasonal})


def weekly_blocks(fc: pd.DataFrame) -> pd.DataFrame:
    """Sum the forecast in consecutive 7-day blocks starting at the first forecast day."""
    f = fc.copy()
    f["block"] = np.arange(len(f)) // 7
    g = f.groupby("block").agg(From=("date", "min"), To=("date", "max"), Days=("date", "count"), Forecast=("forecast", "sum")).reset_index(drop=True)
    g["Forecast"] = g["Forecast"].round(2)
    return g


def reliability_assessment(res: Optional[dict], daily: pd.Series, H: int) -> tuple[str, list[str]]:
    """Plain-language reliability label + warnings. Thresholds are simple documented rules of thumb."""
    warns: list[str] = []
    if len(daily) < 365:
        warns.append("Less than 1 year of history: yearly seasonality (festivals, monthly seasons) cannot be learned.")
    recent = daily.iloc[-90:] if len(daily) >= 90 else daily
    if len(recent) and (recent == 0).mean() > 0.3:
        warns.append("More than 30% of recent days have zero sales; forecasts for such intermittent sales are less precise.")
    if (daily < 0).any():
        warns.append("Negative daily totals (returns) were treated as 0 for model training.")
    if H > 14:
        warns.append("Forecast errors tend to grow with the horizon because each day is predicted from earlier predictions.")
    if res is None:
        warns.append("This forecast was NOT validated (history too short) - treat it as a rough guide only.")
        return "Not validated", warns
    hold = res["holdout_table"].set_index("model")
    sel, base = res["selected"], BASELINE
    w = hold.loc[sel, "WAPE_%"] if sel in hold.index else float("nan")
    wb = hold.loc[base, "WAPE_%"] if base in hold.index else float("nan")
    if not np.isfinite(w):
        return "Unknown", warns + ["Error percentage could not be computed (sales in the test window were zero)."]
    if sel != base and np.isfinite(wb) and w > wb:
        warns.append("On the final test window the simple weekly-pattern baseline did slightly better than the selected model.")
    label = "Reasonable" if w < 20 else "Moderate" if w < 40 else "Weak"
    if label == "Weak":
        warns.append(f"Typical error on the test window was {w:.0f}% of sales - use the forecast with great caution.")
    return label, warns


def forecast_business_series(daily: pd.Series, H: int, progress: Optional[Callable[[float, str], None]] = None) -> dict:
    """Train/validate/select on ONE customer series (in memory) and forecast the next H days."""
    n = len(daily)
    ready = forecast_readiness(n, H)
    if ready["level"] == "none":
        raise InsufficientDataError(ready["reason"])
    panel = build_customer_panel(daily, H)
    res = None
    if ready["level"] == "baseline":
        fut = seasonal_naive_forecast(panel.Y, n - 1, H)
        model_name = BASELINE
    else:
        res = run_comparison(panel, H, [BASELINE] + available_ml_models(), selection_metric="WAPE_%",
                             n_folds=ready["folds"], progress=progress, with_importance=False)
        fut, model_name = res["future"], res["selected"]
    dates = panel.dates[n:n + H]
    fc = pd.DataFrame({"date": dates, "weekday": [WEEKDAYS[d.dayofweek] for d in dates], "forecast": np.round(fut[0], 2)})
    label, warns = reliability_assessment(res, daily, H)
    return {"forecast": fc, "history": daily, "model": model_name, "readiness": ready, "reliability": label,
            "warnings": warns, "result": res, "horizon": H, "train_range": (daily.index[0], daily.index[-1])}


# =============================================================================
# === SECTION 8: Kaggle ML Lab (data loading, EDA, training, artifacts)
# =============================================================================
KAGGLE_FILES = {  # name -> required?
    "train.csv": True, "stores.csv": True, "test.csv": False, "oil.csv": False,
    "holidays_events.csv": False, "transactions.csv": False, "sample_submission.csv": False,
}


def kaggle_file_status() -> pd.DataFrame:
    rows = []
    for name, req in KAGGLE_FILES.items():
        p = RAW_DIR / name
        rows.append({"File": name, "Required": "yes" if req else "optional", "Found": p.is_file(),
                     "Size (MB)": round(p.stat().st_size / 1024 / 1024, 2) if p.is_file() else None})
    return pd.DataFrame(rows)


def kaggle_signature() -> str:
    parts = []
    for name in KAGGLE_FILES:
        p = RAW_DIR / name
        parts.append(f"{name}:{p.stat().st_size if p.is_file() else 0}")
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]


def kaggle_data_available() -> bool:
    return all((RAW_DIR / n).is_file() for n, req in KAGGLE_FILES.items() if req)


def read_kaggle_files() -> dict:
    """Read the Kaggle files from data/raw (relative to the project). Missing optional files become None."""
    train = pd.read_csv(RAW_DIR / "train.csv", usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
                        dtype={"store_nbr": "int16", "family": "category", "sales": "float32", "onpromotion": "int16"},
                        parse_dates=["date"])
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    need = {"date", "store_nbr", "family", "sales", "onpromotion"}
    if not need <= set(train.columns):
        raise ValueError(f"train.csv is missing columns: {sorted(need - set(train.columns))}")
    b = {"train": train, "stores": stores, "test": None, "oil": None, "holidays": None, "transactions": None, "sample": None}
    if (RAW_DIR / "test.csv").is_file():
        b["test"] = pd.read_csv(RAW_DIR / "test.csv", parse_dates=["date"])
    if (RAW_DIR / "oil.csv").is_file():
        b["oil"] = pd.read_csv(RAW_DIR / "oil.csv", parse_dates=["date"])
    if (RAW_DIR / "holidays_events.csv").is_file():
        b["holidays"] = pd.read_csv(RAW_DIR / "holidays_events.csv", parse_dates=["date"])
    if (RAW_DIR / "transactions.csv").is_file():
        b["transactions"] = pd.read_csv(RAW_DIR / "transactions.csv", parse_dates=["date"])
    if (RAW_DIR / "sample_submission.csv").is_file():
        b["sample"] = pd.read_csv(RAW_DIR / "sample_submission.csv")
    return b


@st.cache_resource(show_spinner=False)
def load_kaggle_bundle(signature: str) -> dict:
    """Cached for all sessions - safe because this is PUBLIC demo data, never customer data."""
    LOG.info("Loading Kaggle files (signature %s)", signature)
    return read_kaggle_files()


def data_signature(b: dict) -> str:
    tr = b["train"]
    txt = f"{len(tr)}|{tr['date'].min()}|{tr['date'].max()}|{float(tr['sales'].sum()):.1f}"
    return hashlib.md5(txt.encode()).hexdigest()[:12]


def kaggle_holiday_flags(holidays: Optional[pd.DataFrame], stores: pd.DataFrame, dates: pd.DatetimeIndex, store_ids: np.ndarray):
    """(is_national_holiday[D], is_event[D], local_or_regional_holiday[n_stores, D]) - all known in advance."""
    D = len(dates)
    nat, evt = np.zeros(D, np.float32), np.zeros(D, np.float32)
    loc = np.zeros((len(store_ids), D), np.float32)
    if holidays is None or holidays.empty:
        return nat, evt, loc
    h = holidays.copy()
    transferred = h["transferred"].astype(str).str.lower().eq("true")
    h = h[~transferred]  # a transferred holiday is NOT celebrated on its original date
    idx = pd.Series(np.arange(D), index=dates)
    celebrated = h[h["type"].isin(["Holiday", "Transfer", "Additional", "Bridge"])]
    nat_days = celebrated.loc[celebrated["locale"] == "National", "date"]
    nat[idx.reindex(nat_days.unique()).dropna().astype(int).to_numpy()] = 1.0
    ev_days = h.loc[(h["type"] == "Event") & (h["locale"] == "National"), "date"]
    evt[idx.reindex(ev_days.unique()).dropna().astype(int).to_numpy()] = 1.0
    st_info = stores.set_index("store_nbr").reindex(store_ids)
    for kind, col in (("Local", "city"), ("Regional", "state")):
        sub = celebrated[celebrated["locale"] == kind]
        for name, grp in sub.groupby("locale_name"):
            rows = np.where(st_info[col].to_numpy() == name)[0]
            cols = idx.reindex(grp["date"].unique()).dropna().astype(int).to_numpy()
            if len(rows) and len(cols):
                loc[np.ix_(rows, cols)] = 1.0
    return nat, evt, loc


def build_kaggle_panel(b: dict, H: int = KAGGLE_H) -> Panel:
    tr, stores, te = b["train"], b["stores"], b["test"]
    first, last = tr["date"].min(), tr["date"].max()
    n_obs = (last - first).days + 1
    dates = pd.date_range(first, periods=n_obs + H, freq="D")
    D = len(dates)
    store_ids = np.sort(tr["store_nbr"].unique())
    families = list(tr["family"].cat.categories) if hasattr(tr["family"], "cat") else sorted(tr["family"].unique())
    F, NS = len(families), len(store_ids)
    S = NS * F
    sid = np.searchsorted(store_ids, tr["store_nbr"].to_numpy()) * F + (
        tr["family"].cat.codes.to_numpy() if hasattr(tr["family"], "cat") else pd.Categorical(tr["family"], categories=families).codes)
    did = (tr["date"] - first).dt.days.to_numpy()
    Y = np.full((S, D), np.nan)
    Y[sid, did] = tr["sales"].to_numpy(dtype=float)
    P = np.zeros((S, D), np.float32)
    P[sid, did] = tr["onpromotion"].to_numpy(dtype=np.float32)
    obs = np.zeros(D, bool)
    obs[np.unique(did)] = True
    Y[:, :n_obs] = np.nan_to_num(Y[:, :n_obs], nan=0.0)  # dates absent from the file (e.g. 25 Dec) = closed, 0 sales
    promo_src = "assumed 0 (test.csv not available)"
    if te is not None:
        t_fam = pd.Categorical(te["family"], categories=families).codes
        t_store = np.searchsorted(store_ids, te["store_nbr"].to_numpy())
        t_store = np.clip(t_store, 0, NS - 1)
        ok = (t_fam >= 0) & (store_ids[t_store] == te["store_nbr"].to_numpy())
        t_did = (te["date"] - first).dt.days.to_numpy()
        ok &= (t_did >= 0) & (t_did < D)
        P[(t_store * F + t_fam)[ok], t_did[ok]] = te["onpromotion"].to_numpy(dtype=np.float32)[ok]
        promo_src = "test.csv (planned promotions supplied in advance)"
    cs = np.concatenate([np.zeros((S, 1), np.float32), np.cumsum(P, axis=1, dtype=np.float64).astype(np.float32)], axis=1)
    j = np.arange(D)
    promo_mean_7 = (cs[:, j + 1] - cs[:, np.maximum(j - 6, 0)]) / np.minimum(j + 1, 7)

    nat, evt, loc = kaggle_holiday_flags(b["holidays"], stores, dates, store_ids)
    day = calendar_day_features(dates, seasonal=True)
    day["is_nat_holiday"], day["is_event"] = nat, evt
    day["is_new_year"] = ((dates.month == 1) & (dates.day == 1)).astype(np.float32)
    if b["oil"] is not None:
        oil = b["oil"].set_index("date")["dcoilwtico"].reindex(dates).ffill().bfill()
        day[f"oil_lag{H}"] = oil.shift(H).bfill().to_numpy(dtype=np.float32)  # only prices >= H days old are used
    st_info = stores.set_index("store_nbr").reindex(store_ids)
    type_codes = {t: i for i, t in enumerate(sorted(stores["type"].astype(str).unique()))}
    series = pd.DataFrame({
        "store_nbr": np.repeat(store_ids, F).astype(np.float32),
        "family_code": np.tile(np.arange(F), NS).astype(np.float32),
        "store_type_code": np.repeat(st_info["type"].astype(str).map(type_codes).fillna(-1).to_numpy(), F).astype(np.float32),
        "cluster": np.repeat(st_info["cluster"].fillna(-1).to_numpy(), F).astype(np.float32),
    })
    sd = {"onpromotion": P, "promo_mean_7": promo_mean_7.astype(np.float32),
          "local_holiday": np.repeat(loc, F, axis=0)}
    return Panel(dates=dates, series=series, Y=Y, n_obs=n_obs, day_feats=day, sd_feats=sd,
                 static_cols=["store_nbr", "family_code", "store_type_code", "cluster"],
                 cat_cols=["dow", "month", "family_code", "store_type_code"], train_day_mask=np.concatenate([obs[:n_obs], np.zeros(H, bool)]),
                 min_train_days=365,
                 meta={"store_ids": store_ids, "families": families, "promo_source": promo_src,
                       "series_store": np.repeat(store_ids, F), "series_family": np.tile(np.array(families, dtype=object), NS)})


# ---------------- EDA (computed from the real files; no hard-coded numbers) ----------------
def compute_kaggle_eda(b: dict) -> dict:
    tr, stores = b["train"], b["stores"]
    eda: dict = {}
    sales = tr["sales"].to_numpy()
    daily = tr.groupby("date")["sales"].sum().rename("sales").reset_index()
    eda["daily"] = daily
    full = pd.date_range(daily["date"].min(), daily["date"].max())
    missing_dates = [d.strftime("%Y-%m-%d") for d in full.difference(pd.DatetimeIndex(daily["date"]))]
    pos = sales[sales > 0]
    q1, q3 = np.percentile(pos, [25, 75]) if len(pos) else (0, 0)
    eda["facts"] = {
        "rows": int(len(tr)), "stores": int(tr["store_nbr"].nunique()), "families": int(tr["family"].nunique()),
        "series": int(tr.groupby(["store_nbr", "family"], observed=True).ngroups),
        "date_min": str(daily["date"].min().date()), "date_max": str(daily["date"].max().date()), "days": int(len(daily)),
        "missing_dates": missing_dates, "zero_share": float((sales == 0).mean()), "negative_sales": int((sales < 0).sum()),
        "duplicate_keys": int(tr.duplicated(["date", "store_nbr", "family"]).sum()),
        "missing_values": {c: int(tr[c].isna().sum()) for c in tr.columns},
        "sales_max": float(sales.max()), "sales_mean": float(sales.mean()), "sales_median": float(np.median(sales)),
        "outliers_iqr3": int((pos > q3 + 3 * (q3 - q1)).sum()) if len(pos) else 0, "outlier_threshold": float(q3 + 3 * (q3 - q1)),
        "promo_share": float((tr["onpromotion"] > 0).mean()),
    }
    if b["test"] is not None:
        te = b["test"]
        eda["facts"]["test_range"] = (str(te["date"].min().date()), str(te["date"].max().date()))
        eda["facts"]["test_rows"] = int(len(te))
        eda["facts"]["test_columns"] = list(te.columns)
    eda["dow"] = daily.assign(dow=daily["date"].dt.dayofweek).groupby("dow")["sales"].mean().rename("avg_daily_sales").reset_index()
    eda["monthly"] = daily.set_index("date")["sales"].resample("MS").sum().rename("sales").reset_index()
    fam = tr.groupby("family", observed=True)["sales"].agg(total="sum", mean="mean").reset_index()
    fam["zero_share"] = (tr["sales"] == 0).groupby(tr["family"], observed=True).mean().to_numpy()
    eda["family"] = fam.sort_values("total", ascending=False).reset_index(drop=True)
    sto = tr.groupby("store_nbr")["sales"].sum().rename("total").reset_index().merge(stores, on="store_nbr", how="left")
    eda["store"] = sto.sort_values("total", ascending=False).reset_index(drop=True)
    promo = tr.assign(on_promo=tr["onpromotion"] > 0).groupby("on_promo")["sales"].agg(rows="count", mean="mean", median="median").reset_index()
    eda["promo"] = promo
    pf = tr.assign(on_promo=tr["onpromotion"] > 0).groupby(["family", "on_promo"], observed=True)["sales"].mean().unstack("on_promo")
    pf.columns = ["no_promo_mean" if not c else "promo_mean" for c in pf.columns]
    eda["promo_family"] = pf.reset_index()
    hist, edges = np.histogram(np.log1p(pos), bins=60) if len(pos) else (np.array([]), np.array([]))
    eda["dist"] = pd.DataFrame({"log1p_sales_bin_start": edges[:-1], "count": hist})
    flags = None
    if b["holidays"] is not None:
        nat, evt, _ = kaggle_holiday_flags(b["holidays"], stores, pd.DatetimeIndex(daily["date"]), np.array([], dtype=int))
        d2 = daily.assign(group=np.where(nat > 0, "National holiday", np.where(evt > 0, "National event", "Regular day")))
        eda["holiday"] = d2.groupby("group")["sales"].agg(days="count", avg_daily_sales="mean").reset_index()
        flags = True
    if b["oil"] is not None:
        o = daily.merge(b["oil"], on="date", how="left").dropna(subset=["dcoilwtico"])
        eda["oil"] = o
        eda["facts"]["corr_oil_sales"] = float(o["sales"].corr(o["dcoilwtico"])) if len(o) > 2 else None
    if b["transactions"] is not None:
        sd = tr.groupby(["date", "store_nbr"])["sales"].sum().reset_index().merge(b["transactions"], on=["date", "store_nbr"], how="inner")
        eda["facts"]["corr_transactions_sales"] = float(sd["sales"].corr(sd["transactions"])) if len(sd) > 2 else None
        eda["transactions_sample"] = sd.sample(min(4000, len(sd)), random_state=SEED)
    files = []
    for name, df_key in (("train.csv", "train"), ("test.csv", "test"), ("stores.csv", "stores"), ("oil.csv", "oil"),
                         ("holidays_events.csv", "holidays"), ("transactions.csv", "transactions"), ("sample_submission.csv", "sample")):
        df = b.get(df_key)
        if df is not None:
            files.append({"File": name, "Rows": len(df), "Columns": ", ".join(map(str, df.columns)),
                          "Missing cells": int(df.isna().sum().sum())})
    eda["files"] = pd.DataFrame(files)
    return eda


# ---------------- training, packaging and artifacts ----------------
def _env_versions() -> dict:
    return {"app_version": APP_VERSION, "sklearn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
            "lightgbm": getattr(lgb, "__version__", None) if HAS_LIGHTGBM else None}


@st.cache_resource(show_spinner=False)
def get_kaggle_panel(signature: str) -> Panel:
    """Panel built once from the (public) Kaggle files; shared by split previews and training."""
    return build_kaggle_panel(load_kaggle_bundle(signature), KAGGLE_H)


def run_kaggle_lab(b: dict, model_names: list[str], pcts=DEFAULT_SPLIT,
                   progress: Optional[Callable[[float, str], None]] = None, panel: Optional[Panel] = None) -> tuple[dict, object]:
    """Chronological train/validation/test workflow on the real Kaggle data. Returns (results, final_model)."""
    panel = panel if panel is not None else build_kaggle_panel(b, KAGGLE_H)
    res = run_split_comparison(panel, KAGGLE_H, [BASELINE] + model_names, pcts=pcts, selection_metric="RMSLE",
                               progress=progress, with_importance=True)
    ta = res["test_arrays"]
    S, T = ta["actual"].shape
    store, fam = panel.meta["series_store"], panel.meta["series_family"]
    long = pd.DataFrame({
        "store_nbr": np.repeat(store, T), "family": np.repeat(fam, T), "date": np.tile(ta["dates"], S),
        "actual": ta["actual"].ravel(), "pred_selected": ta["selected"].ravel(), "pred_baseline": ta["baseline"].ravel(),
        "horizon_day": np.tile(ta["horizon"], S)})
    long = long[np.tile(ta["mask"], S)].reset_index(drop=True)
    H = KAGGLE_H
    future = None
    if res["future"] is not None:
        fd = panel.dates[panel.n_obs:panel.n_obs + H]
        future = pd.DataFrame({"date": np.tile(fd, S), "store_nbr": np.repeat(store, H), "family": np.repeat(fam, H),
                               "sales": res["future"].ravel()})
        if b["test"] is not None:
            tt = b["test"][["id", "date", "store_nbr", "family", "onpromotion"]].copy()
            tt["family"] = tt["family"].astype(str)
            future["family"] = future["family"].astype(str)
            future = tt.merge(future, on=["date", "store_nbr", "family"], how="left")
    results = {
        "meta": {**_env_versions(), "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "data_signature": data_signature(b), "horizon": H, "models_requested": [BASELINE] + model_names,
                 "split_pcts": tuple(float(x) for x in pcts), "seed": SEED, "feature_cols": res["feature_cols"],
                 "promo_source": panel.meta["promo_source"], "seconds": round(res["seconds"], 1)},
        "plan": {k: v for k, v in res["plan"].items()}, "split_table": res["split_table"],
        "n_rows_total": int(len(b["train"])), "n_series": res["n_series"], "n_features": res["n_features"],
        "val_table": res["val_table"], "val_summary": res["val_summary"], "val_by_horizon": res["val_by_horizon"],
        "selected": res["selected"], "selection_metric": res["selection_metric"], "errors": res["errors"],
        "test_table": res["test_table"], "test_by_horizon": res["test_by_horizon"], "test_long": long,
        "train_perf": res["train_perf"], "importance": res["importance"],
        "importance_source": res["importance"].attrs.get("source") if res["importance"] is not None else None,
        "future": future,
    }
    return results, res["final_model"]


def save_kaggle_artifacts(results: dict, final_model) -> None:
    joblib.dump(results, artifact_path("reports", "ml_lab_results.joblib", create_dir=True), compress=3)
    summary = {"meta": results["meta"], "selected": results["selected"],
               "validation_summary": results["val_summary"].round(4).to_dict(orient="records"),
               "test": results["test_table"].round(4).to_dict(orient="records"),
               "splits": results["split_table"].astype(str).to_dict(orient="records"), "errors": results["errors"]}
    artifact_path("reports", "ml_lab_summary.json", create_dir=True).write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    if results.get("future") is not None:
        fut = results["future"]
        cols = [c for c in ("id", "date", "store_nbr", "family", "onpromotion", "sales") if c in fut.columns]
        fut[cols].to_csv(artifact_path("processed", "kaggle_forecast_next16.csv", create_dir=True), index=False)
    if final_model is not None:
        joblib.dump({"model": final_model, "feature_cols": results["meta"]["feature_cols"], "meta": results["meta"], "selected": results["selected"]},
                    artifact_path("models", "kaggle_final_model.joblib", create_dir=True), compress=3)


def check_artifact_meta(meta: dict, signature: Optional[str] = None) -> tuple[bool, str]:
    """Is a saved artifact safe to reuse with this code and (optionally) this dataset?"""
    cur = _env_versions()
    if meta.get("app_version") != cur["app_version"]:
        return False, f"Artifact was made by app version {meta.get('app_version')}, this is {cur['app_version']}."
    if str(meta.get("sklearn", "")).split(".")[:2] != cur["sklearn"].split(".")[:2]:
        return False, f"Artifact was trained with scikit-learn {meta.get('sklearn')}; installed is {cur['sklearn']}."
    if signature is not None and meta.get("data_signature") != signature:
        return False, "The Kaggle training data has changed since the artifact was created."
    return True, "compatible"


def load_saved_results(signature: Optional[str] = None) -> tuple[Optional[dict], str]:
    p = artifact_path("reports", "ml_lab_results.joblib")
    if not p.is_file():
        return None, "No saved results yet. Train the models in the 'Train & evaluate' tab."
    try:
        res = joblib.load(p)
        ok, msg = check_artifact_meta(res["meta"], signature)
        return (res, msg) if ok else (None, msg + " Please retrain.")
    except Exception as exc:
        LOG.warning("Could not load saved results: %s", exc)
        return None, "The saved results could not be read. Please retrain."


def forecast_with_saved_model(b: dict) -> pd.DataFrame:
    """Inference only (no training): load the saved model, validate compatibility, forecast the next 16 days."""
    p = artifact_path("models", "kaggle_final_model.joblib")
    if not p.is_file():
        raise FileNotFoundError("No saved model. Train in the 'Train & evaluate' tab first (the selected model must be a machine-learning model).")
    art = joblib.load(p)
    ok, msg = check_artifact_meta(art["meta"], data_signature(b))
    if not ok:
        raise ValueError(msg + " Please retrain.")
    panel = build_kaggle_panel(b, KAGGLE_H)
    if art["feature_cols"] != panel.feature_names():
        raise ValueError("The saved model uses a different feature set than this version of the app. Please retrain.")
    Yl = to_log_matrix(panel.Y)
    fut = recursive_forecast(art["model"], panel, Yl, panel.n_obs - 1, KAGGLE_H)
    H, S = KAGGLE_H, panel.n_series
    fd = panel.dates[panel.n_obs:panel.n_obs + H]
    out = pd.DataFrame({"date": np.tile(fd, S), "store_nbr": np.repeat(panel.meta["series_store"], H),
                        "family": np.repeat(panel.meta["series_family"], H).astype(str), "sales": fut.ravel()})
    if b["test"] is not None:
        tt = b["test"][["id", "date", "store_nbr", "family"]].copy()
        tt["family"] = tt["family"].astype(str)
        out = tt.merge(out, on=["date", "store_nbr", "family"], how="left")
    return out


# =============================================================================
# === SECTION 9: Plotly chart helpers
# =============================================================================
PALETTE = ["#2E5BFF", "#00A884", "#F2994A", "#E5484D", "#8E5BD9", "#12A6B8", "#5B6B82", "#D6409F"]
PALETTE_DARK = ["#7C9BFF", "#35D0A5", "#FFB566", "#FF7A7F", "#B79BFF", "#4FD3E3", "#A9B6CC", "#FF8FCF"]

# Theme colours. Text/background pairs are chosen to meet WCAG AA contrast (>= 4.5:1); tests check this.
THEMES = {
    "light": {"bg": "#FFFFFF", "bg2": "#F4F6FB", "text": "#1B1F2A", "muted": "#4A5568", "border": "#C9D0DE", "accent": "#2E5BFF",
              "on_accent": "#FFFFFF", "grid": "#E3E7F0", "card": "rgba(46,91,255,0.07)", "badge_bg": "#E8EEFF", "badge_fg": "#1D3FB8"},
    "dark": {"bg": "#0E1117", "bg2": "#1A1F2B", "text": "#F2F4F8", "muted": "#AEB6C5", "border": "#3A4358", "accent": "#7C9BFF",
             "on_accent": "#0B1020", "grid": "#2C3445", "card": "rgba(124,155,255,0.13)", "badge_bg": "#26324F", "badge_fg": "#C9D6FF"},
}


def is_dark() -> bool:
    """Dark mode flag; lives in st.session_state['ui_dark'] so it survives reruns and never touches data/settings."""
    return bool(st.session_state.get("ui_dark", False))


def theme_colors(dark: Optional[bool] = None) -> dict:
    return THEMES["dark" if (is_dark() if dark is None else dark) else "light"]


def _pal() -> list:
    return PALETTE_DARK if is_dark() else PALETTE


def contrast_ratio(hex_a: str, hex_b: str) -> float:
    """WCAG 2.x contrast ratio between two #RRGGBB colours."""
    def lum(h: str) -> float:
        rgb = [int(h.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    la, lb = sorted((lum(hex_a), lum(hex_b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def plotly_theme_layout(dark: Optional[bool] = None) -> dict:
    """Layout and axis styling applied to every figure so charts match the app theme."""
    d = (is_dark() if dark is None else dark)
    c = THEMES["dark" if d else "light"]
    return {
        "layout": {"template": "plotly_dark" if d else "plotly_white", "paper_bgcolor": c["bg"], "plot_bgcolor": c["bg"],
                   "font": {"color": c["text"]}, "legend": {"font": {"color": c["text"]}, "bgcolor": "rgba(0,0,0,0)"},
                   "hoverlabel": {"bgcolor": c["bg2"], "font": {"color": c["text"]}}},
        "axes": {"gridcolor": c["grid"], "zerolinecolor": c["grid"], "linecolor": c["border"], "tickfont": {"color": c["text"]},
                 "title_font": {"color": c["text"]}},
    }


def _layout(fig, title: str, x_title: Optional[str] = None, y_title: Optional[str] = None, height: int = 380):
    th = plotly_theme_layout()
    fig.update_layout(title=dict(text=title, x=0.01, font=dict(color=theme_colors()["text"])), height=height,
                      margin=dict(l=10, r=10, t=55, b=10), hovermode="x unified", **th["layout"])
    fig.update_layout(legend=dict(orientation="h", y=-0.22, font=dict(color=theme_colors()["text"]), bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(title_text=x_title, **th["axes"])
    fig.update_yaxes(title_text=y_title, **th["axes"])
    return fig


def fig_lines(series_map: dict, title: str, y_title: str, x_title: str = "Date", dashed: tuple = (), height: int = 380):
    fig = go.Figure()
    for i, (name, s) in enumerate(series_map.items()):
        fig.add_trace(go.Scatter(x=list(s.index), y=[float(v) for v in s.values], mode="lines", name=str(name),
                                 line=dict(color=_pal()[i % len(_pal())], dash="dot" if name in dashed else "solid", width=2)))
    return _layout(fig, title, x_title, y_title, height)


def fig_bar(labels, values, title: str, x_title: str = "", y_title: str = "", horizontal: bool = False, height: int = 380, color: Optional[str] = None):
    labels = [str(x) for x in labels]
    values = [float(v) for v in values]
    if horizontal:
        fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=color or _pal()[0]))
        fig.update_yaxes(autorange="reversed")
    else:
        fig = go.Figure(go.Bar(x=labels, y=values, marker_color=color or _pal()[0]))
    fig.update_layout(hovermode="closest")
    return _layout(fig, title, x_title, y_title, height).update_layout(hovermode="closest")


def fig_grouped_bar(labels, series_map: dict, title: str, y_title: str = "", height: int = 380):
    fig = go.Figure()
    for i, (name, vals) in enumerate(series_map.items()):
        fig.add_trace(go.Bar(x=[str(x) for x in labels], y=[float(v) for v in vals], name=str(name), marker_color=_pal()[i % len(_pal())]))
    fig.update_layout(barmode="group")
    return _layout(fig, title, None, y_title, height).update_layout(hovermode="closest")


def fig_hist(values, title: str, x_title: str, nbins: int = 60, height: int = 340):
    fig = go.Figure(go.Histogram(x=[float(v) for v in values], nbinsx=nbins, marker_color=_pal()[0]))
    return _layout(fig, title, x_title, "Count", height).update_layout(hovermode="closest")


def fig_scatter(x, y, title: str, x_title: str, y_title: str, height: int = 380, log: bool = False):
    fig = go.Figure(go.Scatter(x=[float(v) for v in x], y=[float(v) for v in y], mode="markers",
                               marker=dict(size=4, opacity=0.5, color=_pal()[0])))
    if log:
        fig.update_xaxes(type="log")
        fig.update_yaxes(type="log")
    return _layout(fig, title, x_title, y_title, height).update_layout(hovermode="closest")


def fig_pareto(labels, values, title: str, y_title: str, height: int = 400):
    labels, values = [str(x) for x in labels], [float(v) for v in values]
    total = sum(values) or 1.0
    cum = list(np.cumsum(values) / total * 100)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=values, name=y_title, marker_color=_pal()[0]))
    fig.add_trace(go.Scatter(x=labels, y=cum, name="Cumulative share of the shown products %", yaxis="y2", mode="lines+markers",
                             line=dict(color=_pal()[2])))
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", range=[0, 105], title="Cumulative %",
                                  gridcolor=theme_colors()["grid"], tickfont=dict(color=theme_colors()["text"]), title_font=dict(color=theme_colors()["text"])))
    return _layout(fig, title, None, y_title, height).update_layout(hovermode="x unified")


# =============================================================================
# === SECTION 10: Streamlit UI
# =============================================================================
def show_plot(fig, key: Optional[str] = None) -> None:
    try:
        st.plotly_chart(fig, use_container_width=True, key=key, theme=None)  # theme=None: our own light/dark styling is used
    except TypeError:  # newer Streamlit versions replace use_container_width
        st.plotly_chart(fig, width="stretch", key=key, theme=None)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(4)
    try:
        st.dataframe(d, use_container_width=True, hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(d, hide_index=True, **kwargs)


def build_theme_css(dark: Optional[bool] = None) -> str:
    """Static CSS + colour constants only (no user data is ever placed in CSS/HTML)."""
    d = (is_dark() if dark is None else dark)
    c = THEMES["dark" if d else "light"]
    css = """<style>
    :root {color-scheme: %(scheme)s;}
    .block-container {padding-top: 1.6rem; max-width: 1280px;}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {background-color: %(bg)s; color: %(text)s;}
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div {background-color: %(bg2)s;}
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp li, .stApp label, .stApp legend,
    [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div {color: %(text)s;}
    [data-testid="stCaptionContainer"], [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {color: %(muted)s;}
    .stApp a {color: %(accent)s;}
    [data-testid="stMetric"] {background: %(card)s; border: 1px solid %(border)s; padding: 0.7rem 0.9rem; border-radius: 12px;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    [data-testid="stExpander"], [data-testid="stForm"] {border-color: %(border)s;}
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {color: %(text)s;}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"], .stApp input, .stApp textarea
        {background-color: %(bg2)s; color: %(text)s; border-color: %(border)s;}
    [data-baseweb="popover"], [data-baseweb="popover"] ul, [data-baseweb="menu"] {background-color: %(bg2)s; color: %(text)s;}
    [data-baseweb="popover"] li, [data-baseweb="menu"] li {color: %(text)s;}
    button[role="tab"], button[role="tab"] p {color: %(muted)s;}
    button[role="tab"][aria-selected="true"], button[role="tab"][aria-selected="true"] p {color: %(text)s;}
    [data-testid="stBaseButton-secondary"], button[kind="secondary"], [data-testid="stDownloadButton"] button
        {background-color: %(bg2)s; color: %(text)s; border: 1px solid %(border)s;}
    [data-testid="stBaseButton-primary"], button[kind="primary"] {background-color: %(accent)s; color: %(on_accent)s; border: 1px solid %(accent)s;}
    [data-testid="stBaseButton-primary"] p, button[kind="primary"] p {color: %(on_accent)s;}
    [data-testid="stFileUploaderDropzone"] {background-color: %(bg2)s; border-color: %(border)s;}
    [data-testid="stFileUploaderDropzone"] *, [data-testid="stSidebar"] label p {color: %(text)s;}
    [data-testid="stAlert"] {background-color: %(alert_bg)s; border: 1px solid %(border)s;}
    .stApp [data-testid="stAlert"] p, .stApp [data-testid="stAlert"] li {color: %(text)s;}
    [data-testid="stCode"], pre, code {background-color: %(bg2)s; color: %(text)s;}
    %(df_rule)s
    .stApp .riq-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
                       background:%(badge_bg)s; color:%(badge_fg)s; margin-right:6px;}
    .stApp .riq-badge.est {background:#FFF1DC; color:#7A4300;} .stApp .riq-badge.sug {background:#E3F7EF; color:#0B5A42;}
    </style>""" % {**c, "scheme": "dark" if d else "light", "alert_bg": "rgba(255,255,255,0.06)" if d else c["bg2"],
                   # st.dataframe is drawn on a canvas that CSS cannot recolour directly; inverting it is the usual workaround in dark mode
                   "df_rule": '[data-testid="stDataFrame"] {filter: invert(0.92) hue-rotate(180deg);}' if d else ""}
    return css


def inject_css() -> None:
    st.markdown(build_theme_css(), unsafe_allow_html=True)  # static text + palette constants only


def init_state() -> None:
    st.session_state.setdefault("biz_uploader_n", 0)
    st.session_state.setdefault("biz_currency", "")
    st.session_state.setdefault("ui_dark", False)
    for k, v in zip(("ml_split_tr", "ml_split_va", "ml_split_te"), DEFAULT_SPLIT):
        st.session_state.setdefault(k, v)


def _biz_data_keys() -> list:
    """Session keys that hold customer data or results derived from it (not the uploader widget itself)."""
    keep = ("biz_uploader", "biz_currency")
    return [k for k in list(st.session_state.keys()) if str(k).startswith("biz_") and not str(k).startswith(keep)]


def clear_business_session() -> None:
    """Remove the customer's data and every result derived from it from THIS browser session."""
    for k in _biz_data_keys():
        del st.session_state[k]
    st.session_state["biz_uploader_n"] = st.session_state.get("biz_uploader_n", 0) + 1  # resets the file widget
    LOG.info("Business session cleared")


def get_prep() -> Optional[Prepared]:
    return st.session_state.get("biz_prep")


def empty_state() -> None:
    st.info("No data yet. Go to **1 · Upload & Mapping**, upload a CSV file and confirm the column mapping.")


def _measure_picker(prep: Prepared, key: str) -> str:
    measures = prep.info["measures"]
    if len(measures) == 1:
        return measures[0]
    names = {m: measure_label(m)[0] for m in measures}
    choice = st.radio("Measure", [names[m] for m in measures], horizontal=True, key=key, help="Analyse money (sales amount) or units.")
    return [m for m in measures if names[m] == choice][0]


# ---------------------------------------------------------------- Business: upload
EXAMPLE_SCHEMA = pd.DataFrame({
    "order_date": ["2025-01-02", "2025-01-02", "2025-01-03"], "product_name": ["Tea 250g", "Rice 5kg", "Tea 250g"],
    "category": ["Beverages", "Staples", "Beverages"], "qty": [3, 1, 2], "unit_price": [95.0, 420.0, 95.0],
    "total_sales": [285.0, 420.0, 190.0], "store": ["Main", "Main", "Main"]})


def page_upload() -> None:
    st.header("1 · Upload & Mapping")
    st.write("Upload a CSV of your sales. Your file is read in memory for this browser session only; it is **not saved to disk** by this app.")
    with st.expander("What should my file look like? (example layout - not real data)"):
        show_df(EXAMPLE_SCHEMA)
        st.markdown(
            "- **One row per sale (or per day/product)**; the first row holds column names.\n"
            "- Minimum: a **sales amount** or **quantity** column. A **date** column is needed for trends and forecasts.\n"
            "- Optional: product, category, store/branch, promotion flag, invoice/transaction ID, unit price.\n"
            "- Column names can differ (e.g. `qty`, `units_sold`, `revenue`) - you confirm the mapping below.\n"
            f"- CSV only, up to {MAX_UPLOAD_MB} MB and {MAX_ROWS:,} rows. In Excel: *File → Save As → CSV*.")
    n = st.session_state.get("biz_uploader_n", 0)
    up = st.file_uploader("Choose a CSV file", type=["csv"], accept_multiple_files=False, key=f"biz_uploader_{n}",
                          help=f"CSV files only, max {MAX_UPLOAD_MB} MB. Nothing is written to disk.")
    if up is not None:
        ident = f"{getattr(up, 'file_id', '')}|{up.name}|{getattr(up, 'size', '')}"  # cheap: avoids re-reading a big file on every rerun
        if st.session_state.get("biz_upload_ident") != ident:
            for k in _biz_data_keys():
                del st.session_state[k]
            try:
                with st.spinner("Checking your file (large files can take a minute)..."):
                    raw_bytes = up.getvalue()
                    df, info = validate_and_read_csv(raw_bytes, up.name)
                    del raw_bytes
                    det = detect_columns(df)
                st.session_state.update({"biz_raw": df, "biz_upload_info": info, "biz_detect": det, "biz_digest": info["digest"],
                                         "biz_upload_ident": ident})
            except UploadError as exc:
                st.session_state.update({"biz_upload_ident": ident, "biz_upload_error": str(exc)})
                st.error(str(exc))
                return
            except Exception:
                LOG.exception("Unexpected upload failure")
                msg = "Something unexpected went wrong while reading the file. Please check that it is a normal CSV and try again."
                st.session_state.update({"biz_upload_ident": ident, "biz_upload_error": msg})
                st.error(msg)
                return
        elif st.session_state.get("biz_upload_error"):  # same rejected file on a rerun: do not re-read it
            st.error(st.session_state["biz_upload_error"])
            return
    raw: Optional[pd.DataFrame] = st.session_state.get("biz_raw")
    if raw is None:
        st.info("Choose a CSV file above to begin. Don't have one yet? See the example layout.")
        return
    info, det = st.session_state["biz_upload_info"], st.session_state["biz_detect"]
    st.success(f"Loaded **{md_escape(info['display_name'])}** - {info['n_rows']:,} rows, {info['n_cols']} columns "
               f"({info['size_mb']:.1f} MB, encoding {info['encoding']}, separator '{info['delimiter']}').")
    for w in info["warnings"]:
        st.warning(w)
    st.subheader("Preview (first 20 rows, exactly as uploaded)")
    show_df(raw.head(20))

    st.subheader("Match your columns")
    st.caption("We guessed which column is which. Please confirm or correct - fields marked ⚠ were uncertain.")
    cols = list(raw.columns)
    none_label = "(not in my file)"
    with st.form("biz_mapping_form"):
        mapping: dict = {}
        left, right = st.columns(2)
        for i, (f_name, spec) in enumerate(FIELD_SPECS.items()):
            d = det[f_name]
            idx = cols.index(d["column"]) + 1 if d["column"] in cols else 0
            label = spec["label"] + (" ⚠" if d["uncertain"] and d["column"] else "")
            hint = f"Guess: {d['column']} ({d['confidence']} confidence)" if d["column"] else "No likely column found."
            with (left if i % 2 == 0 else right):
                pick = st.selectbox(label, [none_label] + cols, index=idx, key=f"biz_map_{st.session_state['biz_digest'][:8]}_{f_name}", help=hint)
            mapping[f_name] = None if pick == none_label else pick
        mapping["_inventory"] = det.get("_inventory", [])
        date_choice = st.selectbox("Date format", ["Auto-detect", "Day first (31/12/2025)", "Month first (12/31/2025)"],
                                   help="Only matters for dates like 03/04/2025 that could be read two ways.")
        c1, c2 = st.columns(2)
        drop_dups = c1.checkbox("Remove exact duplicate rows", value=False,
                                help="Off by default: identical rows can be genuine repeat sales. Turn on only if you know they are accidental copies.")
        excl_neg = c2.checkbox("Exclude negative sales/quantity rows", value=False,
                               help="Off by default: negatives are often returns/refunds and are kept as net sales.")
        submitted = st.form_submit_button("Confirm mapping & analyze", type="primary")
    if submitted:
        errors, warns = validate_mapping(raw, mapping)
        for e in errors:
            st.error(e)
        if not errors:
            mode = {"Auto-detect": "auto", "Day first (31/12/2025)": "day_first", "Month first (12/31/2025)": "month_first"}[date_choice]
            try:
                with st.spinner("Cleaning and analysing..."):
                    prep = prepare_data(raw, mapping, mode, drop_dups, excl_neg)
                st.session_state["biz_prep"] = prep
                for k in ("biz_fc", "biz_fc_key"):
                    st.session_state.pop(k, None)
                for w in warns:
                    st.warning(w)
                st.success("Done! Use the pages in the sidebar to explore your data.")
            except Exception:
                LOG.exception("prepare_data failed")
                st.error("The data could not be processed with this mapping. Please re-check the column choices (especially date and sales).")
    prep = get_prep()
    if prep is not None:
        ds = prep.info["dataset"]
        st.subheader("What we found")
        st.markdown(f"**Dataset type:** {ds['label']}  \n{ds['explanation']}")
        if not ds["can_forecast"]:
            st.warning("Forecasting is not available for this file. Descriptive analysis is shown where possible.")
        for w in prep.info["warnings"]:
            st.warning(w)


# ---------------------------------------------------------------- Business: filters
def sidebar_filters(prep: Prepared) -> dict:
    df = prep.df
    flt: dict = {}
    st.sidebar.markdown("**Filters**")
    if "date" in df.columns and len(df):
        lo, hi = df["date"].min().date(), df["date"].max().date()
        picked = st.sidebar.date_input("Period", value=(lo, hi), min_value=lo, max_value=hi, key="biz_flt_dates")
        if isinstance(picked, (tuple, list)) and len(picked) == 2:
            flt["date_range"] = (picked[0], picked[1])
    for col, key, label in (("store", "stores", "Store / branch"), ("category", "categories", "Category"), ("product", "products", "Product")):
        if col in df.columns:
            if col == "product" and df[col].nunique() > 2000:
                opts = top_table(df, "product", prep.info["primary_measure"], n=2000)["product"].tolist()
                st.sidebar.caption("Only the 2,000 top products can be picked here.")
            else:
                opts = sorted(df[col].dropna().astype(str).unique().tolist())
            flt[key] = st.sidebar.multiselect(label, opts, key=f"biz_flt_{key}")
    return flt


# ---------------------------------------------------------------- Business: overview
def page_overview(prep: Prepared, flt: dict) -> None:
    st.header("Business Overview")
    df = apply_filters(prep.df, flt)
    if df.empty:
        st.warning("No rows match the current filters.")
        return
    measure = _measure_picker(prep, "biz_ov_measure")
    label, unit = measure_label(measure)
    sym = st.session_state.get("biz_currency", "")
    if "date" in df.columns:
        st.caption(f"Period: **{df['date'].min():%d %b %Y} → {df['date'].max():%d %b %Y}** · Measure: **{label}** ({unit})")
    kpis = compute_kpis(df, prep.info, sym)
    for row_start in range(0, len(kpis), 4):
        cols = st.columns(4)
        for col, k in zip(cols, kpis[row_start:row_start + 4]):
            col.metric(k["label"], k["value"], help=k["help"])
    if "date" not in df.columns:
        st.info("There is no date column, so trends cannot be shown.")
        return
    daily = daily_totals(df, measure)
    g = period_growth(daily)
    c1, c2 = st.columns(2)
    if g:
        c1.metric(f"Last {g['days']} days vs previous {g['days']}", fmt_pct(g["growth_pct"]),
                  help=f"{g['current_range'][0]:%d %b}–{g['current_range'][1]:%d %b %Y} compared with {g['previous_range'][0]:%d %b}–{g['previous_range'][1]:%d %b %Y}.")
        if g["yoy_pct"] is not None:
            c2.metric("Same weeks one year earlier", fmt_pct(g["yoy_pct"]), help="Latest 28 days vs the same 28 days 52 weeks earlier.")
    else:
        c1.caption("Growth needs at least 56 days of history.")
    gran = st.radio("View", ["Daily", "Weekly", "Monthly"], horizontal=True, key="biz_ov_gran")
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[gran]
    series = resample_totals(daily, freq)
    lines = {f"{gran} {label.lower()}": series}
    if freq == "D" and len(series) >= 14:
        lines["7-day average"] = series.rolling(7).mean()
    show_plot(fig_lines(lines, f"{gran} {label.lower()}", f"{label} ({unit})"), key="biz_ov_trend")
    st.caption("Days with no records are shown as 0. The first/last week or month may be partial. Weeks end on Sunday.")


# ---------------------------------------------------------------- Business: sales & products
def page_products(prep: Prepared, flt: dict) -> None:
    st.header("Sales & Product Analysis")
    df = apply_filters(prep.df, flt)
    if df.empty:
        st.warning("No rows match the current filters.")
        return
    measure = _measure_picker(prep, "biz_pr_measure")
    label, unit = measure_label(measure)
    tabs_def = []
    if "product" in df.columns:
        tabs_def.append("Products")
    if "category" in df.columns:
        tabs_def.append("Categories")
    if "store" in df.columns:
        tabs_def.append("Stores")
    if "date" in df.columns:
        tabs_def.append("Time patterns")
    if "promotion" in df.columns:
        tabs_def.append("Promotions")
    if {"price", "quantity"} <= set(df.columns):
        tabs_def.append("Price & quantity")
    if not tabs_def:
        st.info("Your file has no product, category, store, date, promotion or price columns, so only the overall totals on the Overview page are available.")
        return
    tabs = dict(zip(tabs_def, st.tabs(tabs_def)))
    if "Products" in tabs:
        with tabs["Products"]:
            n = st.slider("How many products to show", 5, 30, 10, key="biz_pr_n")
            top = top_table(df, "product", measure, n=n)
            show_plot(fig_bar(top["product"], top[measure], f"Top {n} products by {label.lower()}", y_title=f"{label} ({unit})", horizontal=True, height=max(320, 28 * n + 120)), key="biz_pr_top")
            show_plot(fig_pareto(top["product"], top[measure], "Contribution to total (Pareto)", label), key="biz_pr_pareto")
            low = top_table(df[df[measure] > 0], "product", measure, n=n, ascending=True)
            st.markdown(f"**Lowest {n} selling products** (products with at least some positive sales)")
            show_df(low)
            st.caption("'Share %' is the product's share of all sales in the selected period.")
    if "Categories" in tabs:
        with tabs["Categories"]:
            allc = top_table(df, "category", measure, n=1000)
            show_plot(fig_bar(allc["category"].head(15), allc[measure].head(15), "Top categories", y_title=label, horizontal=True), key="biz_cat_top")
            st.markdown("**Lowest-performing categories**")
            show_df(allc.sort_values(measure).head(10))
    if "Stores" in tabs:
        with tabs["Stores"]:
            allst = top_table(df, "store", measure, n=1000)
            show_plot(fig_bar(allst["store"].head(20), allst[measure].head(20), "Store / branch comparison", y_title=label), key="biz_store_bar")
            show_df(allst)
            st.caption("Stores that started or stopped trading during the period will look smaller; compare with care.")
    if "Time patterns" in tabs:
        with tabs["Time patterns"]:
            daily = daily_totals(df, measure)
            wd = weekday_pattern(daily)
            if wd is not None:
                show_plot(fig_bar(wd["Weekday"], wd["Average per day"], "Average per day by weekday", y_title=f"Average daily {label.lower()}"), key="biz_wd")
            else:
                st.info("Weekday patterns need at least 28 days of data.")
            mt = monthly_table(daily)
            if len(mt):
                fig = fig_bar(mt["month"].dt.strftime("%b %Y"), mt["total"], "Monthly totals", y_title=label)
                show_plot(fig, key="biz_month")
                if (~mt["complete"]).any():
                    st.caption("Partial months (first/last month of the data) are included and can look low.")
                comp = mt[mt["complete"]]
                if comp["month"].dt.year.nunique() >= 2:
                    ym = comp.assign(year=comp["month"].dt.year, m=comp["month"].dt.month)
                    piv = ym.pivot_table(index="m", columns="year", values="total", aggfunc="sum")
                    show_plot(fig_lines({str(y): piv[y].dropna() for y in piv.columns}, "Seasonality: same month in different years", label, x_title="Month number"), key="biz_season")
    if "Promotions" in tabs:
        with tabs["Promotions"]:
            pc = promo_comparison(df, measure)
            if pc is None:
                st.info("Promotion analysis needs records both with and without promotion.")
            else:
                show_plot(fig_bar(pc["Group"], pc["Average per record"], f"Average {label.lower()} per record", y_title=label), key="biz_promo")
                show_df(pc)
                st.warning("This shows an **association**, not proof that promotions caused the difference. Promotions are often run on "
                           "different products, days or stores, which can change sales by themselves.")
    if "Price & quantity" in tabs:
        with tabs["Price & quantity"]:
            d = df.dropna(subset=["price", "quantity"])
            d = d[(d["price"] > 0) & (d["quantity"] > 0)]
            if len(d) < 30:
                st.info("Not enough rows with valid price and quantity.")
            else:
                s = d if len(d) <= 5000 else d.sample(5000, random_state=SEED)
                show_plot(fig_scatter(s["price"], s["quantity"], "Unit price vs quantity per record", "Unit price", "Quantity"), key="biz_pq")
                corr = float(d["price"].corr(d["quantity"], method="spearman"))
                st.caption(f"Chart shows a random sample of {len(s):,} of {len(d):,} records. Rank correlation (Spearman) = {corr:.2f}. "
                           "Different products have different prices, so this is not a price-elasticity estimate.")


# ---------------------------------------------------------------- Business: data quality
def page_quality(prep: Prepared) -> None:
    st.header("Data Quality")
    raw = st.session_state.get("biz_raw")
    if raw is None:
        empty_state()
        return
    q = quality_report(raw, prep)
    c = st.columns(4)
    c[0].metric("Rows uploaded", fmt_num(q["rows"]))
    c[1].metric("Columns", fmt_num(q["cols"]))
    c[2].metric("Rows after cleaning", fmt_num(q["rows_after_cleaning"]))
    c[3].metric("Exact duplicate rows", fmt_num(q["duplicate_rows"]), help="Counted in the uploaded file. Not removed unless you chose to.")
    c = st.columns(4)
    c[0].metric("Unreadable / missing dates", fmt_num(q["invalid_dates"]))
    c[1].metric("Negative values", fmt_num(q["negative"]) if q["negative"] is not None else "n/a", help="In the main measure; possibly returns.")
    c[2].metric("Zero values", fmt_num(q["zero"]) if q["zero"] is not None else "n/a")
    c[3].metric("Possible outliers", fmt_num(q["outliers"]) if q["outliers"] is not None else "n/a",
                help="Flagged only, never removed. Rule: above Q3 + 3 x IQR of positive values.")
    st.subheader("Columns, types and missing values")
    show_df(q["column_table"])
    st.subheader("Cleaning actions performed")
    if q["cleaning_log"]:
        show_df(pd.DataFrame(q["cleaning_log"]))
    else:
        st.write("No rows were removed or changed.")
    st.subheader("Warnings")
    if q["warnings"]:
        for w in q["warnings"]:
            st.warning(w)
    else:
        st.write("No warnings.")
    out = prep.info.get("outliers_df")
    if out is not None and len(out):
        st.subheader("Largest flagged values (top 20, for review)")
        show_df(out)
        st.caption(f"Threshold used: {fmt_num(q['outlier_threshold'], 2)}. Large values may be real bulk orders - review before deciding.")
    st.subheader("Rules and assumptions used")
    st.markdown(
        "- Rows without a readable date are left out of time analysis (counted above).\n"
        "- Missing or unreadable numbers are treated as **missing**, not zero.\n"
        "- Negative values are kept and counted as net sales unless you chose to exclude them.\n"
        "- Exact duplicates are kept unless you chose to remove them.\n"
        "- Days with no records are shown as zero sales in trends and used as zero in forecasting.\n"
        "- Revenue is calculated as quantity x unit price **only** when no sales column exists and both are valid.")


# ---------------------------------------------------------------- Business: forecasting
def _series_for_level(prep: Prepared, measure: str, level: str, value: Optional[str]) -> pd.Series:
    df = prep.df
    col = {"By store": "store", "By category": "category", "By product": "product"}.get(level)
    if col and value is not None:
        df = df[df[col].astype("string") == value]
    return daily_totals(df, measure)


def page_forecast(prep: Prepared) -> None:
    st.header("Sales Forecasting")
    ds = prep.info["dataset"]
    if not ds["can_forecast"]:
        st.info(ds["explanation"])
        return
    st.caption("Forecasts use your whole file with the selections below (the sidebar filters do not apply here). "
               "Your own data trains a model **in memory for this session only**; the Kaggle-trained model is never applied to your data.")
    measure = _measure_picker(prep, "biz_fc_measure")
    levels = ["All data (total)"]
    for col, lab in (("store", "By store"), ("category", "By category"), ("product", "By product")):
        if col in prep.df.columns:
            levels.append(lab)
    level = st.selectbox("Forecast level", levels, key="biz_fc_level",
                         help="Only levels that exist in your file are offered. Product-level forecasts are noisier than totals.")
    value = None
    if level != "All data (total)":
        col = {"By store": "store", "By category": "category", "By product": "product"}[level]
        opts = top_table(prep.df, col, measure, n=500)[col].tolist()
        value = st.selectbox(f"Choose {col}", opts, key="biz_fc_value")
    H = st.select_slider("Forecast horizon (days)", options=[7, 14, 21, 28], value=14, key="biz_fc_h")
    daily = _series_for_level(prep, measure, level, value)
    if daily.empty:
        st.warning("No data for this selection.")
        return
    ready = forecast_readiness(len(daily), H)
    st.write(f"History for this selection: **{len(daily)} days** ({daily.index.min():%d %b %Y} → {daily.index.max():%d %b %Y}).")
    if ready["level"] == "none":
        st.error(ready["reason"])
        return
    if ready["level"] == "baseline":
        st.warning(ready["reason"] + " Only a simple 'same weekday last week' forecast is possible, and it cannot be validated.")
    else:
        st.success(ready["reason"])
    key = (measure, level, value, H, prep.info["rows_out"])
    if st.button("Train and forecast", type="primary", key="biz_fc_btn"):
        bar = st.progress(0.0, text="Starting...")
        try:
            fc = forecast_business_series(daily, H, progress=lambda f, m: bar.progress(float(min(max(f, 0.0), 1.0)), text=m))
            fc["measure"], fc["level"], fc["value"] = measure, level, value
            st.session_state["biz_fc"], st.session_state["biz_fc_key"] = fc, key
            bar.empty()
        except InsufficientDataError as exc:
            bar.empty()
            st.error(str(exc))
        except Exception:
            bar.empty()
            LOG.exception("Business forecast failed")
            st.error("The forecast could not be completed for this selection. Try a different level or a shorter horizon.")
    fc = st.session_state.get("biz_fc")
    if not fc or st.session_state.get("biz_fc_key") != key:
        st.info("Press **Train and forecast** to generate a forecast for the current selection.")
        return
    label, unit = measure_label(measure)
    f = fc["forecast"]
    c = st.columns(4)
    c[0].metric("Model used", fc["model"])
    c[1].metric("Reliability", fc["reliability"], help="Based on the error on the final test window (see 'How good is this forecast?').")
    c[2].metric(f"Forecast total ({H} days)", fmt_compact(f["forecast"].sum(), st.session_state.get("biz_currency", "") if measure == "sales" else ""))
    c[3].metric("Trained on", f"{fc['train_range'][0]:%d %b %Y} → {fc['train_range'][1]:%d %b %Y}")
    for w in fc["warnings"]:
        st.warning(w)
    hist = fc["history"].iloc[-120:]
    show_plot(fig_lines({"History": hist, "Forecast": f.set_index("date")["forecast"]}, f"{label}: history and {H}-day forecast", f"{label} ({unit})", dashed=("Forecast",)), key="biz_fc_chart")
    st.caption("No prediction interval is shown: no validated interval method is implemented, and an unmeasured interval would be misleading.")
    view = st.radio("Forecast table", ["By day", "By 7-day block"], horizontal=True, key="biz_fc_view")
    tbl = f.copy() if view == "By day" else weekly_blocks(f)
    show_df(tbl)
    st.download_button("Download forecast (CSV)", df_to_csv_bytes(f), file_name="retailiq_forecast.csv", mime="text/csv", key="biz_fc_dl")
    res = fc["result"]
    with st.expander("How good is this forecast? (validation details)"):
        if res is None:
            st.write("Not validated: the history is too short to hold out test data.")
        else:
            pl = res["plan"]
            st.markdown(
                f"- Models are trained only on earlier days and tested on **later** days (never shuffled).\n"
                f"- Validation windows: {', '.join(f'{a:%d %b}–{b:%d %b %Y}' for a, b in pl['fold_windows'])}\n"
                f"- Final test window (used once, after choosing the model): **{pl['holdout_window'][0]:%d %b}–{pl['holdout_window'][1]:%d %b %Y}**\n"
                f"- Model chosen by lowest average WAPE (error as % of sales) on the validation windows.")
            st.markdown("**Validation results (average over validation windows)**")
            show_df(res["val_summary"])
            st.markdown("**Final test window**")
            show_df(res["holdout_table"])
            ha = res["holdout_arrays"]
            idx = pd.DatetimeIndex(ha["dates"])
            show_plot(fig_lines({"Actual": pd.Series(ha["actual"][0], index=idx), f"Predicted ({res['selected']})": pd.Series(ha["selected"][0], index=idx),
                                 "Seasonal naive": pd.Series(ha["baseline"][0], index=idx)}, "Test window: actual vs predicted", f"{label} ({unit})"), key="biz_fc_hold")
            st.caption("WAPE = total absolute error ÷ total actual sales. MAE/RMSE are in the same units as sales. "
                       "RMSLE needs non-negative values and is blank when negatives are present.")
    st.markdown("**Limitations:** the model only knows your past sales and the calendar. It does not know about price changes, "
                "festivals, weather, stock-outs or new competitors, and it cannot predict one-off events.")


# ---------------------------------------------------------------- Business: recommendations
def page_recommendations(prep: Prepared) -> None:
    st.header("Business Recommendations")
    measure = _measure_picker(prep, "biz_rec_measure")
    st.caption("Based on your **whole uploaded file**. Each point shows its evidence. Labels: "
               "**Observation** = a calculated fact · **Estimate** = a model-based expectation · **Suggestion** = an idea to consider.")
    recs = generate_recommendations(prep.df, measure, st.session_state.get("biz_currency", ""))
    fc = st.session_state.get("biz_fc")
    if fc and fc.get("measure") == measure and fc.get("level") == "All data (total)":
        r = forecast_recommendation(fc)
        if r:
            recs.append(r)
    if not recs:
        st.info("Not enough data to generate recommendations yet.")
    badge = {"Observation": "", "Estimate": " est", "Suggestion": " sug"}
    for r in recs:
        with st.container(border=True):
            st.markdown(f"<span class='riq-badge{badge[r['kind']]}'>{r['kind']}</span>", unsafe_allow_html=True)  # kind is a fixed internal label
            st.markdown(f"**{md_escape(r['title'])}**")
            st.markdown(md_escape(r["text"]))
            if r["evidence"] is not None:
                with st.expander("Evidence"):
                    show_df(r["evidence"])
    with st.expander("What this tool cannot tell you"):
        st.markdown("Profit and margins (no cost data), stock-outs and how much to reorder (no stock levels or supplier lead times), "
                    "and inventory turnover are **not** calculated. Use these observations as a starting point for your own stock checks.")
    kpis = compute_kpis(prep.df, prep.info, st.session_state.get("biz_currency", ""))
    name = st.session_state.get("biz_upload_info", {}).get("display_name", "uploaded file")
    report = build_report_markdown(prep, prep.df, kpis, recs, fc, name)
    st.download_button("Download summary report (Markdown)", report.encode("utf-8"), file_name="retailiq_report.md", mime="text/markdown", key="biz_rep_dl")
    if "date" in prep.df.columns:
        daily = daily_totals(prep.df, measure)
        st.download_button("Download daily totals (CSV)", df_to_csv_bytes(daily.rename("total").reset_index()), file_name="retailiq_daily_totals.csv", mime="text/csv", key="biz_daily_dl")


# ---------------------------------------------------------------- ML Lab
def safe_error_text(exc: BaseException) -> str:
    """Error text for the UI with local paths hidden."""
    return f"{type(exc).__name__}: {str(exc).replace(str(PROJECT_DIR), '<project>')[:300]}"


def load_saved_eda() -> Optional[dict]:
    p = artifact_path("processed", "kaggle_eda.joblib")
    if p.is_file():
        try:
            return joblib.load(p)
        except Exception:
            return None
    return None


@st.cache_resource(show_spinner=False)
def get_kaggle_eda(signature: str) -> dict:
    """EDA tables from the real files (public data; cached for all sessions). Reuses the saved copy when it matches."""
    b = load_kaggle_bundle(signature)
    saved = load_saved_eda()
    if saved and saved.get("facts", {}).get("rows") == len(b["train"]):
        return saved
    eda = compute_kaggle_eda(b)
    try:
        joblib.dump(eda, artifact_path("processed", "kaggle_eda.joblib", create_dir=True), compress=3)
    except Exception:
        LOG.warning("Could not save EDA tables")
    return eda


def render_ml_dataset(eda: dict) -> None:
    f = eda["facts"]
    st.subheader("Files")
    status = kaggle_file_status()
    show_df(status)
    if "files" in eda:
        show_df(eda["files"])
    st.subheader("What the inspection of train.csv found")
    st.markdown(
        f"- **Target:** `sales` (numeric; min 0, median {f['sales_median']:,.1f}, mean {f['sales_mean']:,.1f}, max {f['sales_max']:,.0f}). "
        f"{f['zero_share'] * 100:.1f}% of rows are exactly 0; negative values: {f['negative_sales']}.\n"
        f"- **Time field:** `date`, {f['date_min']} → {f['date_max']} ({f['days']:,} days present).\n"
        f"- **Series:** `store_nbr` x `family` = {f['stores']} stores x {f['families']} product families = {f['series']:,} daily series; {f['rows']:,} rows.\n"
        f"- **Promotion field:** `onpromotion` (number of items on promotion); {f['promo_share'] * 100:.1f}% of rows have promotion > 0.\n"
        f"- **Duplicate (date, store, family) keys:** {f['duplicate_keys']}; missing values: {sum(f['missing_values'].values())}.\n"
        f"- **Dates absent from train.csv:** {', '.join(f['missing_dates']) if f['missing_dates'] else 'none'} (treated as closed days with 0 sales; not used as training targets).")
    if "test_range" in f:
        st.markdown(f"- **test.csv:** {f['test_range'][0]} → {f['test_range'][1]}, {f['test_rows']:,} rows, columns {', '.join(f['test_columns'])} - no `sales` column, so the future must be forecast.")
    st.subheader("How each input is used (leakage control)")
    st.markdown(
        "| Input | Used as | Why it is safe |\n|---|---|---|\n"
        "| Past sales (lags 1/7/14/21/28, rolling mean/std, zero share) | Features | Always read from days **before** the target day; for multi-day forecasts the model's own earlier predictions are used (recursive) |\n"
        "| Calendar (weekday, day of month, month, week, payday, month end) | Features | Known in advance |\n"
        "| National holidays/events, local & regional holidays | Features | Calendar is published in advance; transferred holidays are handled |\n"
        "| `onpromotion` | Feature | **Assumption:** planned promotions are known ahead - Kaggle's test.csv supplies them for the forecast window |\n"
        "| Oil price | Feature, **lagged 16 days** | Future oil prices are unknown, so only prices at least 16 days old are used |\n"
        "| Transactions | EDA only | Not known in advance, so it is not a model input |\n"
        "| Store type, cluster, store, family | Static features | Fixed attributes |")


def render_ml_eda(eda: dict) -> None:
    f = eda["facts"]
    daily = eda["daily"].set_index("date")["sales"]
    show_plot(fig_lines({"Daily total sales": daily, "28-day average": daily.rolling(28).mean()}, "Total daily sales, all stores", "Sales (units)"), key="ml_eda_daily")
    m = eda["monthly"]
    show_plot(fig_bar(m["date"].dt.strftime("%Y-%m"), m["sales"], "Monthly total sales", y_title="Sales"), key="ml_eda_month")
    c1, c2 = st.columns(2)
    with c1:
        d = eda["dow"].assign(day=lambda x: x["dow"].map(lambda i: WEEKDAYS[int(i)]))
        show_plot(fig_bar(d["day"], d["avg_daily_sales"], "Average daily sales by weekday", y_title="Sales"), key="ml_eda_dow")
    with c2:
        show_plot(fig_bar(eda["dist"]["log1p_sales_bin_start"].round(2), eda["dist"]["count"], "Distribution of positive sales (log1p scale)", x_title="log1p(sales)", y_title="Rows"), key="ml_eda_dist")
    st.caption(f"{f['zero_share'] * 100:.1f}% of rows are zero (not shown). {f['outliers_iqr3']:,} positive values exceed Q3 + 3 x IQR = {f['outlier_threshold']:,.0f}; "
               "they are real large sales (e.g. grocery/beverage in big stores) and are kept.")
    fam = eda["family"]
    show_plot(fig_bar(fam["family"].head(15), fam["total"].head(15), "Top 15 product families by total sales", horizontal=True, height=460), key="ml_eda_fam")
    st.markdown("**Families with the most zero-sales rows** (intermittent demand is hard to forecast)")
    show_df(fam.sort_values("zero_share", ascending=False).head(8)[["family", "zero_share", "mean"]])
    sto = eda["store"]
    show_plot(fig_bar(sto["store_nbr"].head(20), sto["total"].head(20), "Top 20 stores by total sales", x_title="Store"), key="ml_eda_store")
    st.subheader("Promotions, holidays and external variables (associations, not causes)")
    c1, c2 = st.columns(2)
    with c1:
        pr = eda["promo"].assign(group=lambda x: x["on_promo"].map({True: "onpromotion > 0", False: "no promotion"}))
        show_plot(fig_grouped_bar(pr["group"], {"Mean sales per row": pr["mean"], "Median sales per row": pr["median"]}, "Sales per store-family-day: promotion vs none", "Sales"), key="ml_eda_promo")
    with c2:
        if "holiday" in eda:
            h = eda["holiday"]
            show_plot(fig_bar(h["group"], h["avg_daily_sales"], "Average daily total sales: holidays vs regular days", y_title="Sales"), key="ml_eda_hol")
    st.caption("Promoted items are usually already popular items, so promotion rows sell more partly because of WHICH items are promoted; this is not an effect estimate.")
    c1, c2 = st.columns(2)
    if "oil" in eda and len(eda["oil"]):
        with c1:
            s = eda["oil"]
            show_plot(fig_scatter(s["dcoilwtico"], s["sales"], f"Daily sales vs oil price (correlation {f.get('corr_oil_sales', float('nan')):.2f})", "Oil price (USD)", "Total daily sales"), key="ml_eda_oil")
    if "transactions_sample" in eda:
        with c2:
            s = eda["transactions_sample"]
            show_plot(fig_scatter(s["transactions"], s["sales"], f"Store-day sales vs transactions (r = {f.get('corr_transactions_sales', float('nan')):.2f}; sample of {len(s):,})", "Transactions", "Store sales"), key="ml_eda_tx")
    st.caption("Correlation measures co-movement only. Both series trend over time, which alone can create correlation.")


def render_ml_results(res: dict) -> None:
    meta, pl = res["meta"], res["plan"]
    st.subheader("Setup")
    c = st.columns(4)
    c[0].metric("Selected model", res["selected"])
    c[1].metric("Series / rows", f"{res['n_series']:,} / {res['n_rows_total']:,}")
    c[2].metric("Features", res["n_features"])
    c[3].metric("Training time", f"{meta['seconds']:.0f}s")
    pc = meta["split_pcts"]
    st.markdown(
        f"- **Chronological split (train / validation / test):** **{pc[0]:g}% / {pc[1]:g}% / {pc[2]:g}%** of the calendar days - never shuffled, no overlap.\n"
        f"- **Models** are fitted on the train split only and compared on the validation split (walk-forward, consecutive non-overlapping windows of up to {meta['horizon']} days, each forecast recursively without refitting).\n"
        f"- **Selection rule:** lowest validation {res['selection_metric']}. Fixed hyper-parameters (no tuning), so the test split cannot influence any choice.\n"
        f"- **Test split** is scored once, only for the baseline and the selected model; the selected model is refitted on train + validation (both earlier than test) for that final test. "
        f"Preprocessing (scaling/one-hot in Ridge) is fitted only on the rows each model trains on.\n"
        f"- Trained {meta['trained_at_utc']} · scikit-learn {meta['sklearn']} · LightGBM {meta['lightgbm'] or 'not installed'} · seed {meta['seed']} · promotions in forecast window: {meta['promo_source']}.")
    st.markdown("**Splits actually used**")
    show_df(res["split_table"])
    if res["errors"]:
        for m, e in res["errors"].items():
            st.error(f"{m} failed to train and was skipped: {e}")

    st.subheader("Model comparison - validation (used for selection)")
    vs = res["val_summary"].sort_values(res["selection_metric"])
    show_df(vs)
    metric = st.selectbox("Chart metric", ["RMSLE", "WAPE_%", "MAE", "RMSE"], key="ml_cmp_metric")
    show_plot(fig_bar(vs["model"], vs[metric], f"Mean validation {metric} (lower is better)", y_title=metric), key="ml_cmp_chart")
    with st.expander("Validation results per model (with fit time and training rows)"):
        show_df(res["val_table"])
    st.caption("MAE = mean absolute error · RMSE = root mean squared error · WAPE = sum of absolute errors ÷ sum of actual sales (%) · "
               "RMSLE = root mean squared error of log(1+sales); predictions below 0 are clipped to 0 for RMSLE, and RMSLE is blank if any actual is negative.")

    st.subheader("Final test - baseline vs selected model (reported separately from validation)")
    ht = res["test_table"]
    show_df(ht)
    if len(ht) == 2:
        b_, s_ = ht.iloc[0], ht.iloc[1]
        imp = {k: (b_[k] - s_[k]) / b_[k] * 100 for k in ("MAE", "RMSE", "WAPE_%", "RMSLE") if b_[k] and np.isfinite(b_[k])}
        st.markdown("**Change vs the seasonal-naive baseline:** " + " · ".join(f"{k} {v:+.1f}% ({'better' if v > 0 else 'worse'})" for k, v in imp.items()))
    st.subheader("Training vs validation vs test (selected model)")
    rows = []
    if res["train_perf"]:
        rows.append({"stage": "Training (in-sample, one-step, last 28 train days)", **{k: res["train_perf"][k] for k in ("MAE", "RMSE", "WAPE_%", "RMSLE")}})
    sel_v = vs[vs["model"] == res["selected"]]
    if len(sel_v):
        rows.append({"stage": f"Validation split (walk-forward, {meta['horizon']}-day windows)", **sel_v.iloc[0][["MAE", "RMSE", "WAPE_%", "RMSLE"]].to_dict()})
    hs = ht[ht["model"] == res["selected"]]
    if len(hs):
        rows.append({"stage": f"Test split (walk-forward, {meta['horizon']}-day windows)", **hs.iloc[0][["MAE", "RMSE", "WAPE_%", "RMSLE"]].to_dict()})
    if rows:
        show_df(pd.DataFrame(rows))
        st.caption("Training numbers use real previous-day values as inputs (easier), so they are expected to look better than the walk-forward validation/test numbers.")

    long = res["test_long"]
    st.subheader("Actual vs predicted (test split)")
    tot = long.groupby("date")[["actual", "pred_selected", "pred_baseline"]].sum()
    show_plot(fig_lines({"Actual": tot["actual"], f"Predicted ({res['selected']})": tot["pred_selected"], "Seasonal naive": tot["pred_baseline"]},
                        "All stores and families combined", "Sales"), key="ml_ap_total")
    c1, c2 = st.columns(2)
    stores = sorted(long["store_nbr"].unique().tolist())
    fams = sorted(long["family"].unique().tolist())
    sel_store = c1.selectbox("Store", stores, key="ml_ap_store")
    sel_fam = c2.selectbox("Product family", fams, key="ml_ap_fam")
    one = long[(long["store_nbr"] == sel_store) & (long["family"] == sel_fam)].set_index("date")
    show_plot(fig_lines({"Actual": one["actual"], f"Predicted ({res['selected']})": one["pred_selected"], "Seasonal naive": one["pred_baseline"]},
                        f"Store {sel_store} · {sel_fam}", "Sales"), key="ml_ap_one")

    st.subheader("Residual and error analysis (test split)")
    resid = long["actual"] - long["pred_selected"]
    lo, hi = np.percentile(resid, [1, 99])
    c1, c2 = st.columns(2)
    with c1:
        show_plot(fig_hist(resid[(resid >= lo) & (resid <= hi)], "Residuals (actual - predicted), middle 98%", "Residual"), key="ml_res_hist")
    with c2:
        s = long.sample(min(5000, len(long)), random_state=SEED)
        show_plot(fig_scatter(s["pred_selected"] + 1, s["actual"] + 1, f"Actual vs predicted, +1, log axes (sample of {len(s):,})", "Predicted + 1", "Actual + 1", log=True), key="ml_res_sc")
    st.caption(f"Mean residual {resid.mean():+.2f} (positive = under-forecast). Residual spread is much larger for high-volume families, which is why WAPE and RMSLE are reported alongside RMSE.")

    def _grp(col):
        d = long.assign(ae=(long["actual"] - long["pred_selected"]).abs(), ab=(long["actual"] - long["pred_baseline"]).abs())
        g = d.groupby(col)[["actual", "ae", "ab"]].sum()
        den = g["actual"].replace(0, np.nan)
        return pd.DataFrame({col: g.index, "actual_total": g["actual"].to_numpy(), "WAPE_%": (g["ae"] / den * 100).to_numpy(),
                             "baseline_WAPE_%": (g["ab"] / den * 100).to_numpy()})
    fam_err = _grp("family").sort_values("WAPE_%", ascending=False)
    sto_err = _grp("store_nbr").sort_values("WAPE_%", ascending=False)
    c1, c2 = st.columns(2)
    with c1:
        show_plot(fig_bar(fam_err["family"].head(12), fam_err["WAPE_%"].head(12), "Hardest product families (highest WAPE %)", horizontal=True, height=420), key="ml_err_fam")
    with c2:
        show_plot(fig_bar(sto_err["store_nbr"].head(12), sto_err["WAPE_%"].head(12), "Hardest stores (highest WAPE %)", horizontal=True, height=420), key="ml_err_sto")
    with st.expander("Full error tables"):
        show_df(fam_err)
        show_df(sto_err)

    st.subheader("Accuracy by forecast horizon")
    hb = res["test_by_horizon"]
    series = {m: g.set_index("horizon_day")["WAPE_%"] for m, g in hb.groupby("model")}
    show_plot(fig_lines(series, "Test-split WAPE % by days ahead within a forecast window", "WAPE %", x_title="Days ahead"), key="ml_hor")
    vh = res["val_by_horizon"]
    show_plot(fig_lines({m: g.set_index("horizon_day")["RMSLE"] for m, g in vh.groupby("model")}, "Validation RMSLE by days ahead (all models)", "RMSLE", x_title="Days ahead"), key="ml_hor_val")

    st.subheader("Which inputs matter most?")
    imp = res["importance"]
    if imp is not None and len(imp):
        top = imp.head(15)
        show_plot(fig_bar(top["feature"], top["importance"], "Permutation importance (increase in squared error on log scale)", horizontal=True, height=460), key="ml_imp")
        st.caption(f"Computed for {res['selected']} on {res.get('importance_source')}, using {imp.attrs.get('rows_used', 'a sample of')} rows (random sample if more than 20,000). "
                   "A bigger bar means the model got worse when that feature was shuffled. This shows what the model relies on, not what causes sales. SHAP is not used.")
    else:
        st.info("Feature importance is not available (the baseline was selected, or importance could not be computed).")

    st.subheader("Business interpretation (computed from the numbers above)")
    lines = []
    n_test_days = int(res["split_table"].iloc[2]["Calendar days"])
    if len(ht) == 2 and np.isfinite(ht.iloc[1]["WAPE_%"]):
        lines.append(f"Over the {n_test_days}-day test split, {res['selected']}'s forecasts were off by {ht.iloc[1]['WAPE_%']:.1f}% of actual sales in total (WAPE), "
                     f"versus {ht.iloc[0]['WAPE_%']:.1f}% for repeating last week's pattern.")
    if len(fam_err):
        lines.append(f"The hardest families to predict were {', '.join(fam_err['family'].head(3).astype(str))}; the easiest were {', '.join(fam_err['family'].tail(3).astype(str))}.")
    tot_actual, tot_pred = long["actual"].sum(), long["pred_selected"].sum()
    lines.append(f"Across all series the model {'over' if tot_pred > tot_actual else 'under'}-forecast total sales by {abs(tot_pred - tot_actual) / tot_actual * 100:.1f}%.")
    st.markdown("\n".join(f"- {l}" for l in lines))
    st.subheader("Limitations")
    st.markdown(
        f"- The test split is one contiguous period ({res['split_table'].iloc[2]['Start']} → {res['split_table'].iloc[2]['End']}); results can differ in other seasons (e.g. December).\n"
        "- Planned promotions for the forecast window are assumed known; real future promotions may change.\n"
        "- Errors accumulate within each recursive forecast window (see the horizon chart).\n"
        "- No prediction intervals are shown: none were implemented or coverage-tested, and unmeasured intervals would be fabricated.\n"
        "- The 2016 Ecuador earthquake and other one-off events are not specifically modelled.\n"
        "- Fixed hyper-parameters, no tuning; the models are a teaching-quality benchmark, not a competition-winning solution.")


def _reset_splits() -> None:
    st.session_state["ml_split_tr"], st.session_state["ml_split_va"], st.session_state["ml_split_te"] = DEFAULT_SPLIT


def _current_split() -> tuple:
    ss = st.session_state
    return (ss.get("ml_split_tr", DEFAULT_SPLIT[0]), ss.get("ml_split_va", DEFAULT_SPLIT[1]), ss.get("ml_split_te", DEFAULT_SPLIT[2]))


def _cfg_key(pcts, models) -> tuple:
    return (tuple(float(x) for x in pcts), tuple(sorted(models)))


def page_ml_lab() -> None:
    st.title("ML Lab")
    st.info("**Dataset in use:** Kaggle *Store Sales - Time Series Forecasting* (public demo data, Ecuadorian retailer Favorita). "
            "Customer uploads are never used or mixed in here.")
    avail = kaggle_data_available()
    sig = kaggle_signature() if avail else None
    b, eda = None, None
    if avail:
        with st.spinner("Loading Kaggle files (first time takes a few seconds)..."):
            b = load_kaggle_bundle(sig)
            eda = get_kaggle_eda(sig)
    else:
        eda = load_saved_eda()
    results = st.session_state.get("ml_results")
    if results is None:
        results, msg = load_saved_results(data_signature(b) if b else None)
        if results is not None:
            st.session_state["ml_results"] = results
    if not avail:
        st.warning("The Kaggle files were not found in `data/raw/`.")
        show_df(kaggle_file_status())
        st.markdown("Download the competition data from Kaggle (*Store Sales - Time Series Forecasting*), unzip it, and place at least "
                    "`train.csv` and `stores.csv` (ideally all 7 files) inside the `data/raw/` folder next to `retail_sales_app.py`, then refresh.")
        if results is None and eda is None:
            return
        st.info("Showing previously saved results/EDA from `artifacts/` (training and live forecasting need the raw files).")
    tabs = st.tabs(["Dataset", "EDA", "Train & evaluate", "Results", "Forecast"])
    with tabs[0]:
        if eda:
            render_ml_dataset(eda)
        else:
            st.info("Dataset summary unavailable.")
    with tabs[1]:
        if eda:
            render_ml_eda(eda)
        else:
            st.info("EDA unavailable.")
    with tabs[2]:
        st.markdown("Compares a **seasonal-naive baseline** with Ridge, Random Forest, HistGradientBoosting"
                    + (" and LightGBM" if HAS_LIGHTGBM else " (LightGBM is optional and not installed)") + " using chronological validation. "
                    "Training on 1,782 series is CPU-heavy: expect several minutes. All models use the full train split (no sliding window).")
        if not avail:
            st.info("Training requires the raw Kaggle files.")
        else:
            models = st.multiselect("Models to train", available_ml_models(), default=available_ml_models(), key="ml_models")
            st.markdown("**Chronological data split** (by calendar days; never shuffled)")
            c1, c2, c3 = st.columns(3)
            c1.number_input("Train %", min_value=1, max_value=98, step=1, key="ml_split_tr", help="Earliest part of the history; models are fitted here.")
            c2.number_input("Validation %", min_value=1, max_value=98, step=1, key="ml_split_va", help="Next part; used to compare models and pick one.")
            c3.number_input("Test %", min_value=1, max_value=98, step=1, key="ml_split_te", help="Latest part; scored once at the end.")
            st.button("Reset to 80 / 10 / 10", key="ml_split_reset", on_click=_reset_splits)
            pcts = _current_split()
            ok_split, split_msg = validate_split_percentages(*pcts)
            split_plan = None
            if not ok_split:
                st.error(split_msg)
            else:
                try:
                    panel = get_kaggle_panel(sig)
                    split_plan = plan_fraction_splits(panel.n_obs, pcts, panel.min_train_days)
                    show_df(split_table(panel, split_plan))
                    st.caption("Rows = store-family-day records present in train.csv. The first 28 days of the train split only provide history for lag "
                               "features. Days absent from the file (25 Dec) are not counted.")
                except InsufficientDataError as exc:
                    st.error(str(exc))
            if results is not None:
                st.success(f"Saved results found (trained {results['meta']['trained_at_utc']}, split "
                           f"{'/'.join(f'{x:g}' for x in results['meta']['split_pcts'])}). Training again will replace them.")
            if st.button("Train & evaluate", type="primary", key="ml_train_btn", disabled=not models or split_plan is None):
                bar = st.progress(0.0, text="Preparing data...")
                try:
                    res, model = run_kaggle_lab(b, models, pcts, progress=lambda f, m: bar.progress(float(min(max(f, 0.0), 1.0)), text=m),
                                                panel=get_kaggle_panel(sig))
                    save_kaggle_artifacts(res, model)
                    st.session_state["ml_results"] = res
                    st.session_state.setdefault("ml_results_cache", {})[_cfg_key(res["meta"]["split_pcts"], models)] = res
                    results = res
                    bar.empty()
                    st.success(f"Done in {res['meta']['seconds']:.0f}s. Selected model: {res['selected']}. See the Results tab.")
                except (ValueError, InsufficientDataError) as exc:
                    bar.empty()
                    st.error(safe_error_text(exc))
                except MemoryError:
                    bar.empty()
                    st.error("Not enough memory. Try fewer models (for example drop Random Forest).")
                except Exception as exc:
                    bar.empty()
                    LOG.exception("Kaggle training failed")
                    st.error("Training failed - " + safe_error_text(exc))
    with tabs[3]:
        if results is None:
            st.info("No results yet. Train the models in the previous tab.")
        else:
            cache = st.session_state.setdefault("ml_results_cache", {})
            cache.setdefault(_cfg_key(results["meta"]["split_pcts"], [m for m in results["meta"]["models_requested"] if m != BASELINE]), results)
            wanted = _cfg_key(_current_split(), st.session_state.get("ml_models") or available_ml_models()) if avail else None
            shown = cache.get(wanted, results) if wanted else results
            if wanted and wanted not in cache:
                pc = shown["meta"]["split_pcts"]
                st.warning(f"The results below were computed with a {pc[0]:g}/{pc[1]:g}/{pc[2]:g} split. The current settings are "
                           f"{'/'.join(f'{x:g}' for x in wanted[0])}: press **Train & evaluate** to update the metrics and charts.")
            render_ml_results(shown)
    with tabs[4]:
        st.markdown("Forecast **2017-08-16 → 2017-08-31** (the 16 days after the training data) for every store and family.")
        results = st.session_state.get("ml_results")
        fut = st.session_state.get("ml_inference")
        if avail and st.button("Forecast with the saved model (no retraining)", key="ml_inf_btn"):
            try:
                with st.spinner("Loading saved model and forecasting..."):
                    fut = forecast_with_saved_model(b)
                st.session_state["ml_inference"] = fut
            except (FileNotFoundError, ValueError) as exc:
                st.error(safe_error_text(exc))
            except Exception as exc:
                LOG.exception("Inference failed")
                st.error("Forecast failed - " + safe_error_text(exc))
        if fut is None and results is not None and results.get("future") is not None:
            fut = results["future"]
            st.caption("Showing the forecast produced at the end of the last training run.")
        if fut is None:
            st.info("No forecast yet.")
        else:
            fut = fut.copy()
            fut["family"] = fut["family"].astype(str)
            c1, c2 = st.columns(2)
            s_sel = c1.selectbox("Store", sorted(fut["store_nbr"].unique().tolist()), key="ml_f_store")
            f_sel = c2.selectbox("Product family", sorted(fut["family"].unique().tolist()), key="ml_f_fam")
            one = fut[(fut["store_nbr"] == s_sel) & (fut["family"] == f_sel)].set_index("date")["sales"]
            lines = {}
            if b is not None:
                h = b["train"]
                h = h[(h["store_nbr"] == s_sel) & (h["family"].astype(str) == f_sel)].set_index("date")["sales"].iloc[-90:]
                lines["History (actual)"] = h.astype(float)
            lines["Forecast"] = one
            show_plot(fig_lines(lines, f"Store {s_sel} · {f_sel}", "Sales", dashed=("Forecast",)), key="ml_f_chart")
            tot = fut.groupby("date")["sales"].sum()
            show_plot(fig_bar(pd.DatetimeIndex(tot.index).strftime("%d %b"), tot.values, "Forecast total sales, all stores", y_title="Sales"), key="ml_f_tot")
            show_df(fut.head(200))
            cols = [c for c in ("id", "sales") if c in fut.columns]
            if cols == ["id", "sales"]:
                st.download_button("Download submission-format CSV (id, sales)", fut[["id", "sales"]].to_csv(index=False).encode(), file_name="kaggle_style_forecast.csv", mime="text/csv", key="ml_f_dl")
            st.download_button("Download full forecast (CSV)", fut.to_csv(index=False).encode(), file_name="kaggle_forecast_full.csv", mime="text/csv", key="ml_f_dl2")
            st.caption("There are no actual values for these dates in the files provided, so this forecast cannot be scored here.")


# ---------------------------------------------------------------- Help & privacy
def page_help() -> None:
    st.header("Help, supported files & privacy")
    st.subheader("Supported CSV formats")
    st.markdown(
        "RetailIQ handles three kinds of files and tells you which one it thinks yours is:\n"
        "1. **Transaction-level** - one row per sale or sale line (often with an invoice/order ID).\n"
        "2. **Daily aggregated** - one row per date (optionally per product and/or store).\n"
        "3. **Inventory** - stock levels only. These cannot be used to forecast sales, and the app says so.\n\n"
        "A **date** is needed for trends and forecasts; a **sales amount** or **quantity** is needed for any analysis. "
        "If sales amount is missing but quantity and unit price are both valid, revenue is calculated as quantity x price. "
        "If only sales amount exists, no quantities, prices, costs or profits are invented. Charts for columns you don't have are simply hidden.")
    rows = [{"Meaning": s["label"], "Column names recognised automatically (examples)": ", ".join((s["strong"] + s["weak"])[:8])} for s in FIELD_SPECS.values()]
    show_df(pd.DataFrame(rows))
    st.caption("Other names are fine - you can pick any column manually on the upload page.")
    st.subheader("Privacy & security - what actually happens")
    st.markdown(
        f"- Only **.csv** files up to **{MAX_UPLOAD_MB} MB / {MAX_ROWS:,} rows** are accepted. Other file types (Excel, programs, images, PDFs) are rejected.\n"
        "- Your file is read **into memory** for your browser session. The app does **not** write it to disk, never uses your file name as a path, "
        "and never executes anything inside a file.\n"
        "- Your data cannot replace the app's code, models or settings: the app only ever writes to a fixed allow-list of its own result files.\n"
        "- Models trained on your data live in memory for your session only and are **not saved**.\n"
        "- Data is **not** stored in a database and there are no accounts. When you close the tab, press **Clear my data**, or the server restarts, "
        "the app's copy is released. Python/hosting memory may not be wiped instantly, and a host can keep its own logs or backups, "
        "so we do not claim guaranteed permanent deletion.\n"
        "- A Streamlit uploader alone is not a full multi-user security system. For a public deployment use hosting-level controls (HTTPS, access control, "
        "per-session resource limits). See the README.")
    st.subheader("Reading the results")
    st.markdown("- **Observation** = a fact calculated from your data. **Estimate** = a model expectation. **Suggestion** = an idea to consider.\n"
                "- Associations (e.g. sales on promotion days) are not proof of cause.\n"
                "- Forecasts are only as good as the history; look at the reliability label and warnings.")


# =============================================================================
# === SECTION 11: main()
# =============================================================================
BIZ_PAGES = ["1 · Upload & Mapping", "Business Overview", "Sales & Products", "Data Quality", "Forecasting", "Recommendations"]


def business_mode() -> None:
    st.sidebar.info("**Business Mode** - analysing **your uploaded file**. Models are trained on your data only, in memory.")
    st.sidebar.text_input("Currency symbol (display only)", key="biz_currency", max_chars=4)
    page = st.sidebar.radio("Page", BIZ_PAGES, key="biz_page")
    if st.sidebar.button("Clear my data", key="biz_clear_btn", help="Removes your uploaded data and all results from this browser session."):
        clear_business_session()
        st.rerun()
    st.sidebar.caption("Clearing releases this session's copy. It cannot guarantee deletion from the host's memory, logs or backups.")
    prep = get_prep()
    if page == BIZ_PAGES[0]:
        page_upload()
    elif prep is None:
        empty_state()
    elif page == "Business Overview":
        page_overview(prep, sidebar_filters(prep))
    elif page == "Sales & Products":
        page_products(prep, sidebar_filters(prep))
    elif page == "Data Quality":
        page_quality(prep)
    elif page == "Forecasting":
        page_forecast(prep)
    else:
        page_recommendations(prep)


def main() -> None:
    st.set_page_config(page_title=f"{APP_NAME} - {APP_TAGLINE}", page_icon="📈", layout="wide")
    setup_logging()
    init_state()
    inject_css()
    st.sidebar.title(f"📈 {APP_NAME}")
    st.sidebar.caption(APP_TAGLINE)
    st.sidebar.toggle("Dark mode", key="ui_dark", help="Switch between light and dark appearance. Your uploaded data, filters and settings are kept.")
    st.sidebar.caption("Appearance: dark mode" if is_dark() else "Appearance: light mode")
    mode = st.sidebar.radio("Mode", ["Business Mode", "ML Lab Mode", "Help & Privacy"], key="mode")
    st.sidebar.divider()
    if mode == "Business Mode":
        business_mode()
    elif mode == "ML Lab Mode":
        st.sidebar.info("**ML Lab Mode** - Kaggle demo dataset and models. Separate from customer data.")
        page_ml_lab()
    else:
        page_help()


if __name__ == "__main__":
    main()
