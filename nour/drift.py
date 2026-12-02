"""Population Stability Index and a drift report."""
from __future__ import annotations

import numpy as np
import pandas as pd

_MISSING_JUMP = 0.1


def _clean_numeric(values) -> np.ndarray:
    arr = pd.Series(values).to_numpy(dtype=float, na_value=np.nan)
    return arr[~np.isnan(arr)]


def _psi_from_proportions(r: np.ndarray, c: np.ndarray, eps: float) -> float:
    r = np.maximum(r, eps)
    c = np.maximum(c, eps)
    return float(np.sum((c - r) * np.log(c / r)))


def psi(reference, current, n_bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index between two 1-D numeric samples.

    Drop NaNs from both; `ValueError` if either is then empty. Interior bin edges are
    `np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])`; a value's bin is
    `np.searchsorted(edges, x, side="right")`. Compute the proportion of each side in each bin,
    floor each proportion at `eps`, then return `sum((c - r) * ln(c / r))` over the bins.
    """
    ref = _clean_numeric(reference)
    cur = _clean_numeric(current)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("psi needs at least one non-NaN value on each side")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1))[1:-1])
    n = len(edges) + 1
    r = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=n) / ref.size
    c = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=n) / cur.size
    return _psi_from_proportions(r, c, eps)


def categorical_psi(reference, current, eps: float = 1e-4) -> float:
    """PSI for a categorical column.

    Drop missing values, compare as strings. Categories are the union of both sides (so a
    category that is new in `current` still counts). Same flooring and formula as `psi`.
    """
    def clean(values) -> list[str]:
        s = pd.Series(values, dtype=object)
        return [str(v) for v in s[~s.isna()]]

    ref, cur = clean(reference), clean(current)
    if not ref or not cur:
        raise ValueError("categorical_psi needs at least one non-missing value on each side")
    cats = sorted(set(ref) | set(cur))
    r_counts = pd.Series(ref).value_counts()
    c_counts = pd.Series(cur).value_counts()
    r = np.array([r_counts.get(k, 0) for k in cats], dtype=float) / len(ref)
    c = np.array([c_counts.get(k, 0) for k in cats], dtype=float) / len(cur)
    return _psi_from_proportions(r, c, eps)


def drift_report(ref_df, cur_df, numeric: list[str], categorical: list[str],
                 threshold: float = 0.2) -> dict:
    """Drift report over the given numeric and categorical columns.

    Returns `{"columns": {col: {"psi", "missing_rate_ref", "missing_rate_cur", "drifted"}},
    "drifted_columns": [...]}`. `drifted` is true when `psi >= threshold` or the column's
    missing rate changed by 0.1 or more (absolute). `drifted_columns` is sorted.
    """
    columns: dict[str, dict] = {}
    for cols, fn in ((numeric, psi), (categorical, categorical_psi)):
        for col in cols:
            try:
                value = fn(ref_df[col], cur_df[col])
            except ValueError:  # a side is entirely missing: PSI undefined, missing rate still speaks
                value = float("nan")
            m_ref = float(ref_df[col].isna().mean())
            m_cur = float(cur_df[col].isna().mean())
            jump = abs(m_cur - m_ref) >= _MISSING_JUMP - 1e-12  # tolerate float error at exactly 0.1
            columns[col] = {
                "psi": value,
                "missing_rate_ref": m_ref,
                "missing_rate_cur": m_cur,
                "drifted": bool(value >= threshold or jump),
            }
    return {"columns": columns,
            "drifted_columns": sorted(c for c, v in columns.items() if v["drifted"])}