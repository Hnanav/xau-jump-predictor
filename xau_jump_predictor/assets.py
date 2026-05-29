"""Cross-asset CSV loading and return-panel construction."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd


REQUIRED_ASSETS = ("xau", "dxy", "oil", "spx")
PLUGGABLE_BLOCKED_ASSETS = ("vix", "real_yield", "spreads", "wire_events")
ASSET_REQUIRED_COLUMNS = {"time", "open", "high", "low", "close"}

ASSET_COVERAGE_COLUMNS = [
    "asset",
    "status",
    "file_path",
    "raw_rows",
    "loaded_rows",
    "start_time",
    "end_time",
    "median_step_minutes",
    "expected_step_minutes",
    "gaps_gt_expected",
    "largest_gap_minutes",
    "duplicate_timestamps_removed",
    "invalid_rows_removed",
    "blocked_reason",
]


def load_assets_dir(
    assets_dir: str | Path | None,
    required_assets: tuple[str, ...] = REQUIRED_ASSETS,
    blocked_assets: tuple[str, ...] = PLUGGABLE_BLOCKED_ASSETS,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load known TradingView-style asset CSVs from a directory.

    Unknown files are ignored. Missing required/pluggable assets are reported as
    blocked rows so downstream reports make data availability explicit.
    """

    if assets_dir is None:
        reason = "No --assets-dir supplied."
        rows = [
            _blocked_coverage_row(asset, "blocked_missing_assets_dir", reason)
            for asset in (*required_assets, *blocked_assets)
        ]
        return {}, pd.DataFrame(rows, columns=ASSET_COVERAGE_COLUMNS)

    root = Path(assets_dir)
    if not root.exists() or not root.is_dir():
        reason = f"Assets directory does not exist: {root}"
        rows = [
            _blocked_coverage_row(asset, "blocked_missing_assets_dir", reason)
            for asset in (*required_assets, *blocked_assets)
        ]
        return {}, pd.DataFrame(rows, columns=ASSET_COVERAGE_COLUMNS)

    loaded: dict[str, pd.DataFrame] = {}
    coverage_rows: list[dict[str, object]] = []
    seen_paths: dict[str, Path] = {}
    for path in sorted(root.glob("*.csv")):
        asset = infer_asset_code(path.name)
        if asset is None:
            continue
        try:
            frame = load_asset_csv(path, asset)
        except ValueError as exc:
            coverage_rows.append(
                _blocked_coverage_row(asset, "blocked_invalid_asset_csv", str(exc), path)
            )
            continue
        if asset in loaded and len(frame) <= len(loaded[asset]):
            continue
        loaded[asset] = frame
        seen_paths[asset] = path

    for asset in required_assets:
        if asset not in loaded:
            coverage_rows.append(
                _blocked_coverage_row(
                    asset,
                    "blocked_missing_required_asset",
                    f"No recognized {asset} CSV found in {root}.",
                )
            )

    for asset in blocked_assets:
        if asset not in loaded:
            coverage_rows.append(
                _blocked_coverage_row(
                    asset,
                    "blocked_missing_optional_asset",
                    f"No timestamped {asset} feed supplied for v1.",
                )
            )

    for asset, frame in sorted(loaded.items()):
        coverage_rows.append(_coverage_row(asset, frame, seen_paths.get(asset)))

    return loaded, pd.DataFrame(coverage_rows, columns=ASSET_COVERAGE_COLUMNS)


def load_asset_csv(path: str | Path, asset: str | None = None) -> pd.DataFrame:
    """Normalize one TradingView-style asset CSV to UTC OHLC rows."""

    input_path = Path(path)
    df = pd.read_csv(input_path)
    missing = sorted(ASSET_REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f"asset CSV is missing required columns: {', '.join(missing)}")

    out = df.copy()
    out["bar_time"] = _parse_epoch_time(out["time"])
    for col in ["open", "high", "low", "close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    volume_col = _volume_column(out)
    if volume_col is not None:
        out["volume"] = pd.to_numeric(out[volume_col], errors="coerce")
    else:
        out["volume"] = np.nan

    raw_rows = len(out)
    valid = out[["bar_time", "open", "high", "low", "close"]].notna().all(axis=1)
    valid &= out[["open", "high", "low", "close"]].gt(0).all(axis=1)
    invalid_rows_removed = int((~valid).sum())
    out = out.loc[valid].copy()
    rows_before_dedup = len(out)
    out = out.sort_values("bar_time").drop_duplicates("bar_time", keep="last")
    duplicate_timestamps_removed = rows_before_dedup - len(out)
    out["asset"] = asset or infer_asset_code(input_path.name) or input_path.stem.lower()
    out["timeframe"] = _timeframe_label(out["bar_time"])
    out = out[
        ["asset", "timeframe", "bar_time", "open", "high", "low", "close", "volume"]
    ].reset_index(drop=True)

    steps = _step_minutes(out["bar_time"])
    median_step = float(steps.median()) if not steps.empty else np.nan
    out.attrs["input_path"] = str(input_path)
    out.attrs["raw_rows"] = int(raw_rows)
    out.attrs["invalid_rows_removed"] = int(invalid_rows_removed)
    out.attrs["duplicate_timestamps_removed"] = int(duplicate_timestamps_removed)
    out.attrs["median_step_minutes"] = median_step
    out.attrs["gaps_gt_expected"] = _gap_count(steps, median_step)
    out.attrs["largest_gap_minutes"] = float(steps.max()) if not steps.empty else np.nan
    return out


def build_aligned_return_panel(
    assets: dict[str, pd.DataFrame],
    base_asset: str = "xau",
    max_gap_multiplier: float = 1.5,
) -> pd.DataFrame:
    """Build a base-asset-timestamp return panel with gap-aware returns."""

    if base_asset not in assets:
        return pd.DataFrame(columns=["bar_time"])

    returns: dict[str, pd.DataFrame] = {}
    for asset, frame in assets.items():
        returns[asset] = _asset_returns(frame, max_gap_multiplier=max_gap_multiplier)

    base = returns[base_asset][["bar_time", f"{base_asset}_return_bps"]].copy()
    if base.empty:
        return pd.DataFrame(columns=["bar_time", f"{base_asset}_return_bps"])

    panel = base.sort_values("bar_time")
    step_minutes = _median_step_from_frame(assets[base_asset])
    tolerance = pd.Timedelta(minutes=max(step_minutes / 2.0 + 1.0, 1.0))
    for asset, frame in sorted(returns.items()):
        if asset == base_asset:
            continue
        col = f"{asset}_return_bps"
        panel = pd.merge_asof(
            panel.sort_values("bar_time"),
            frame[["bar_time", col]].sort_values("bar_time"),
            on="bar_time",
            direction="nearest",
            tolerance=tolerance,
        )
    panel = panel.dropna(subset=[f"{base_asset}_return_bps"]).reset_index(drop=True)
    panel.attrs["base_asset"] = base_asset
    panel.attrs["step_minutes"] = step_minutes
    return panel


def infer_asset_code(filename: str) -> str | None:
    """Infer the canonical asset code from a TradingView export filename."""

    name = filename.lower()
    if "xau" in name or "gold" in name:
        return "xau"
    if "dxy" in name or "dollar" in name:
        return "dxy"
    if "usoil" in name or re.search(r"\boil\b", name):
        return "oil"
    if "spx" in name or "sp500" in name or "s&p" in name:
        return "spx"
    if "vix" in name:
        return "vix"
    if "real" in name and "yield" in name:
        return "real_yield"
    if "spread" in name:
        return "spreads"
    if "wire" in name or "event" in name:
        return "wire_events"
    return None


def _asset_returns(frame: pd.DataFrame, max_gap_multiplier: float) -> pd.DataFrame:
    asset = str(frame["asset"].iloc[0])
    out = frame[["bar_time", "close"]].sort_values("bar_time").copy()
    out["prev_time"] = out["bar_time"].shift(1)
    out["prev_close"] = out["close"].shift(1)
    out["gap_minutes"] = (out["bar_time"] - out["prev_time"]).dt.total_seconds() / 60.0
    median_step = _median_step_from_frame(frame)
    valid_gap = out["gap_minutes"].notna() & (
        out["gap_minutes"] <= median_step * max_gap_multiplier
    )
    valid_price = out["close"].gt(0) & out["prev_close"].gt(0)
    col = f"{asset}_return_bps"
    out[col] = np.nan
    out.loc[valid_gap & valid_price, col] = (
        np.log(out.loc[valid_gap & valid_price, "close"] / out.loc[valid_gap & valid_price, "prev_close"])
        * 10000.0
    )
    return out[["bar_time", col]].dropna().reset_index(drop=True)


def _parse_epoch_time(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    finite = numeric.dropna()
    unit = "s"
    if not finite.empty and finite.median() > 10_000_000_000:
        unit = "ms"
    return pd.to_datetime(numeric, unit=unit, utc=True, errors="coerce")


def _volume_column(df: pd.DataFrame) -> str | None:
    for col in ["Volume", "volume", "tick_volume", "real_volume"]:
        if col in df.columns:
            return col
    return None


def _timeframe_label(times: pd.Series) -> str:
    steps = _step_minutes(times)
    if steps.empty:
        return ""
    median = float(steps.median())
    if not np.isfinite(median):
        return ""
    if median >= 60 and median % 60 == 0:
        return f"H{int(median // 60)}"
    return f"M{int(round(median))}"


def _median_step_from_frame(frame: pd.DataFrame) -> float:
    value = frame.attrs.get("median_step_minutes")
    if value is not None and np.isfinite(value):
        return float(value)
    steps = _step_minutes(frame["bar_time"])
    if steps.empty:
        return 15.0
    return float(steps.median())


def _step_minutes(times: pd.Series) -> pd.Series:
    ordered = pd.to_datetime(times, utc=True, errors="coerce").dropna().sort_values()
    return ordered.diff().dropna().dt.total_seconds() / 60.0


def _gap_count(steps: pd.Series, median_step: float) -> int:
    if steps.empty or not np.isfinite(median_step) or median_step <= 0:
        return 0
    return int((steps > median_step * 1.5).sum())


def _coverage_row(asset: str, frame: pd.DataFrame, path: Path | None) -> dict[str, object]:
    median_step = frame.attrs.get("median_step_minutes", np.nan)
    return {
        "asset": asset,
        "status": "ok",
        "file_path": "" if path is None else str(path),
        "raw_rows": int(frame.attrs.get("raw_rows", len(frame))),
        "loaded_rows": int(len(frame)),
        "start_time": frame["bar_time"].min() if not frame.empty else "",
        "end_time": frame["bar_time"].max() if not frame.empty else "",
        "median_step_minutes": median_step,
        "expected_step_minutes": median_step,
        "gaps_gt_expected": int(frame.attrs.get("gaps_gt_expected", 0)),
        "largest_gap_minutes": frame.attrs.get("largest_gap_minutes", np.nan),
        "duplicate_timestamps_removed": int(frame.attrs.get("duplicate_timestamps_removed", 0)),
        "invalid_rows_removed": int(frame.attrs.get("invalid_rows_removed", 0)),
        "blocked_reason": "",
    }


def _blocked_coverage_row(
    asset: str,
    status: str,
    reason: str,
    path: str | Path | None = None,
) -> dict[str, object]:
    return {
        "asset": asset,
        "status": status,
        "file_path": "" if path is None else str(path),
        "raw_rows": 0,
        "loaded_rows": 0,
        "start_time": "",
        "end_time": "",
        "median_step_minutes": np.nan,
        "expected_step_minutes": np.nan,
        "gaps_gt_expected": 0,
        "largest_gap_minutes": np.nan,
        "duplicate_timestamps_removed": 0,
        "invalid_rows_removed": 0,
        "blocked_reason": reason,
    }
