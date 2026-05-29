"""Cross-asset correlation, shock, and jump-context diagnostics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


TARGET_ASSET = "xau"
DEFAULT_ASSETS = ("xau", "dxy", "oil", "spx")
DEFAULT_HORIZONS_MINUTES = (15, 30, 60, 120)
DEFAULT_DIMENSIONS = tuple(
    f"{asset}_{direction}"
    for asset in DEFAULT_ASSETS
    for direction in ("up", "down")
)


def dimensions_for_assets(assets: tuple[str, ...]) -> tuple[str, ...]:
    """Return directional Hawkes dimensions for one fixed model universe."""

    return tuple(
        f"{asset}_{direction}"
        for asset in assets
        for direction in ("up", "down")
    )

CORRELATION_COLUMNS = [
    "status",
    "asset_x",
    "asset_y",
    "method",
    "scope",
    "window_bars",
    "observations",
    "correlation",
    "rolling_mean_correlation",
    "rolling_last_correlation",
    "rolling_min_correlation",
    "rolling_max_correlation",
    "blocked_reason",
]

LEAD_LAG_COLUMNS = [
    "status",
    "target_asset",
    "factor_asset",
    "lag_minutes",
    "relation",
    "observations",
    "correlation",
    "blocked_reason",
]

SHOCK_EVENT_COLUMNS = [
    "status",
    "event_time",
    "asset",
    "direction",
    "dimension",
    "return_bps",
    "abs_return_bps",
    "threshold_bps",
    "blocked_reason",
]

CONDITIONAL_COLUMNS = [
    "status",
    "source_dimension",
    "source_asset",
    "source_direction",
    "target_dimension",
    "target_asset",
    "target_direction",
    "horizon_minutes",
    "source_event_count",
    "future_target_event_count",
    "conditional_probability",
    "base_probability",
    "uplift_ratio",
    "same_bar_excluded",
    "blocked_reason",
]

JUMP_CONTEXT_COLUMNS = [
    "event_id",
    "jump_start",
    "cross_asset_status",
    "top_cross_asset_driver",
    "hawkes_target_dimension",
    "hawkes_intensity_ratio",
    "hawkes_probability_15m",
    "hawkes_probability_60m",
    "leading_cross_asset_events",
    "simultaneous_cross_asset_events",
    "cross_asset_correlation_summary",
    "blocked_reason",
]

EXPLANATION_CROSS_ASSET_COLUMNS = [
    "cross_asset_status",
    "top_cross_asset_driver",
    "hawkes_target_dimension",
    "hawkes_intensity_ratio",
    "hawkes_probability_15m",
    "hawkes_probability_60m",
    "leading_cross_asset_events",
    "cross_asset_correlation_summary",
]


def build_asset_return_correlations(
    return_panel: pd.DataFrame,
    rolling_window_bars: int = 96,
) -> pd.DataFrame:
    """Compute full-sample and rolling pairwise return correlations."""

    return_cols = _return_columns(return_panel)
    if len(return_cols) < 2:
        return _blocked_frame(
            CORRELATION_COLUMNS,
            "blocked_insufficient_return_columns",
            "At least two aligned asset return columns are required.",
        )

    rows: list[dict[str, object]] = []
    for left_index, left_col in enumerate(return_cols):
        for right_col in return_cols[left_index + 1 :]:
            left_asset = _asset_from_return_col(left_col)
            right_asset = _asset_from_return_col(right_col)
            pair = return_panel[[left_col, right_col]].replace([np.inf, -np.inf], np.nan).dropna()
            for method in ("pearson", "spearman"):
                corr = pair[left_col].corr(pair[right_col], method=method) if len(pair) >= 3 else np.nan
                rolling_left = pair[left_col]
                rolling_right = pair[right_col]
                if method == "spearman":
                    rolling_left = rolling_left.rank()
                    rolling_right = rolling_right.rank()
                rolling = rolling_left.rolling(rolling_window_bars).corr(rolling_right)
                finite_rolling = rolling.replace([np.inf, -np.inf], np.nan).dropna()
                rows.append(
                    {
                        "status": "ok" if np.isfinite(corr) else "blocked_insufficient_observations",
                        "asset_x": left_asset,
                        "asset_y": right_asset,
                        "method": method,
                        "scope": "full_and_rolling",
                        "window_bars": int(rolling_window_bars),
                        "observations": int(len(pair)),
                        "correlation": corr,
                        "rolling_mean_correlation": finite_rolling.mean()
                        if not finite_rolling.empty
                        else np.nan,
                        "rolling_last_correlation": finite_rolling.iloc[-1]
                        if not finite_rolling.empty
                        else np.nan,
                        "rolling_min_correlation": finite_rolling.min()
                        if not finite_rolling.empty
                        else np.nan,
                        "rolling_max_correlation": finite_rolling.max()
                        if not finite_rolling.empty
                        else np.nan,
                        "blocked_reason": "" if np.isfinite(corr) else "Need at least 3 finite paired returns.",
                    }
                )
    return pd.DataFrame(rows, columns=CORRELATION_COLUMNS)


def build_lead_lag_correlations(
    return_panel: pd.DataFrame,
    target_asset: str = TARGET_ASSET,
    max_lag_minutes: int = 120,
) -> pd.DataFrame:
    """Compute target-vs-factor lead/lag correlations.

    Positive lag means the factor return is shifted backward into the target
    timestamp, so the factor led the target by that many minutes.
    """

    target_col = f"{target_asset}_return_bps"
    return_cols = _return_columns(return_panel)
    if target_col not in return_cols:
        return _blocked_frame(
            LEAD_LAG_COLUMNS,
            "blocked_missing_target_returns",
            f"Missing {target_col}.",
        )

    step = _panel_step_minutes(return_panel)
    max_lag_bars = max(0, int(round(max_lag_minutes / step)))
    rows: list[dict[str, object]] = []
    for factor_col in return_cols:
        factor_asset = _asset_from_return_col(factor_col)
        if factor_asset == target_asset:
            continue
        for lag_bars in range(-max_lag_bars, max_lag_bars + 1):
            lag_minutes = int(round(lag_bars * step))
            pair = pd.DataFrame(
                {
                    "target": return_panel[target_col],
                    "factor": return_panel[factor_col].shift(lag_bars),
                }
            ).replace([np.inf, -np.inf], np.nan).dropna()
            corr = pair["target"].corr(pair["factor"]) if len(pair) >= 3 else np.nan
            rows.append(
                {
                    "status": "ok" if np.isfinite(corr) else "blocked_insufficient_observations",
                    "target_asset": target_asset,
                    "factor_asset": factor_asset,
                    "lag_minutes": lag_minutes,
                    "relation": _lag_relation(lag_minutes),
                    "observations": int(len(pair)),
                    "correlation": corr,
                    "blocked_reason": "" if np.isfinite(corr) else "Need at least 3 finite paired returns.",
                }
            )
    return pd.DataFrame(rows, columns=LEAD_LAG_COLUMNS)


def build_asset_shock_events(
    return_panel: pd.DataFrame,
    shock_quantile: float = 0.99,
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS,
) -> pd.DataFrame:
    """Convert aligned return extremes into directional point-process events."""

    if not 0.0 < shock_quantile < 1.0:
        raise ValueError("shock_quantile must be between 0 and 1")

    rows: list[dict[str, object]] = []
    for col in _return_columns(return_panel):
        asset = _asset_from_return_col(col)
        abs_returns = return_panel[col].abs().replace([np.inf, -np.inf], np.nan).dropna()
        if abs_returns.empty:
            continue
        threshold = float(abs_returns.quantile(shock_quantile))
        if not np.isfinite(threshold) or threshold <= 0:
            continue
        shocks = return_panel[return_panel[col].abs() >= threshold][["bar_time", col]].dropna()
        for _, row in shocks.iterrows():
            value = float(row[col])
            direction = "up" if value > 0 else "down"
            dimension = f"{asset}_{direction}"
            if dimension not in dimensions:
                continue
            rows.append(
                {
                    "status": "ok",
                    "event_time": row["bar_time"],
                    "asset": asset,
                    "direction": direction,
                    "dimension": dimension,
                    "return_bps": value,
                    "abs_return_bps": abs(value),
                    "threshold_bps": threshold,
                    "blocked_reason": "",
                }
            )
    if not rows:
        return pd.DataFrame(columns=SHOCK_EVENT_COLUMNS)
    return pd.DataFrame(rows, columns=SHOCK_EVENT_COLUMNS).sort_values(
        ["event_time", "dimension"]
    ).reset_index(drop=True)


def build_conditional_shock_probabilities(
    shock_events: pd.DataFrame,
    return_panel: pd.DataFrame,
    target_asset: str = TARGET_ASSET,
    horizons_minutes: tuple[int, ...] = DEFAULT_HORIZONS_MINUTES,
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS,
) -> pd.DataFrame:
    """Estimate future XAU shock probabilities conditional on current shocks."""

    if shock_events.empty or return_panel.empty:
        return _blocked_frame(
            CONDITIONAL_COLUMNS,
            "blocked_missing_shock_events",
            "No cross-asset shock events are available.",
        )

    step = _panel_step_minutes(return_panel)
    grid = pd.DataFrame({"bar_time": pd.to_datetime(return_panel["bar_time"], utc=True)})
    indicators = grid.set_index("bar_time")
    for dimension in dimensions:
        indicators[dimension] = False
    for _, event in shock_events.iterrows():
        dimension = str(event["dimension"])
        if dimension not in indicators.columns:
            continue
        event_time = pd.Timestamp(event["event_time"])
        if event_time in indicators.index:
            indicators.loc[event_time, dimension] = True

    rows: list[dict[str, object]] = []
    target_dimensions = [
        f"{target_asset}_any",
        f"{target_asset}_up",
        f"{target_asset}_down",
    ]
    for source_dimension in dimensions:
        source_asset, source_direction = source_dimension.split("_", 1)
        source_mask = indicators[source_dimension].astype(bool)
        for target_dimension in target_dimensions:
            if target_dimension.endswith("_any"):
                target_now = indicators.get(f"{target_asset}_up", False) | indicators.get(
                    f"{target_asset}_down", False
                )
                target_direction = "any"
            else:
                target_direction = target_dimension.rsplit("_", 1)[1]
                target_now = indicators[target_dimension].astype(bool)
            for horizon in horizons_minutes:
                bars = max(1, int(round(horizon / step)))
                future = _future_any(target_now, bars)
                valid = future.notna()
                source_valid = source_mask & valid
                source_count = int(source_valid.sum())
                base_probability = float(future[valid].mean()) if valid.any() else np.nan
                if source_count > 0:
                    conditional_probability = float(future[source_valid].mean())
                    future_count = int(future[source_valid].sum())
                else:
                    conditional_probability = np.nan
                    future_count = 0
                uplift = (
                    conditional_probability / base_probability
                    if np.isfinite(conditional_probability)
                    and np.isfinite(base_probability)
                    and base_probability > 0
                    else np.nan
                )
                rows.append(
                    {
                        "status": "ok" if source_count > 0 else "blocked_no_source_events",
                        "source_dimension": source_dimension,
                        "source_asset": source_asset,
                        "source_direction": source_direction,
                        "target_dimension": target_dimension,
                        "target_asset": target_asset,
                        "target_direction": target_direction,
                        "horizon_minutes": int(horizon),
                        "source_event_count": source_count,
                        "future_target_event_count": future_count,
                        "conditional_probability": conditional_probability,
                        "base_probability": base_probability,
                        "uplift_ratio": uplift,
                        "same_bar_excluded": True,
                        "blocked_reason": "" if source_count > 0 else "No source shocks in sample.",
                    }
                )
    return pd.DataFrame(rows, columns=CONDITIONAL_COLUMNS)


def build_jump_cross_asset_context(
    jump_events: pd.DataFrame,
    shock_events: pd.DataFrame,
    lead_lag_correlations: pd.DataFrame,
    hawkes_jump_context: pd.DataFrame | None = None,
    prior_window_minutes: int = 120,
    bar_minutes: float = 15.0,
) -> pd.DataFrame:
    """Attach prior/simultaneous cross-asset context to XAU jump events."""

    hawkes_by_event = (
        hawkes_jump_context.set_index("event_id")
        if hawkes_jump_context is not None
        and not hawkes_jump_context.empty
        and "event_id" in hawkes_jump_context
        else pd.DataFrame()
    )
    rows: list[dict[str, object]] = []
    for _, event in jump_events.iterrows():
        event_id = str(event["event_id"])
        jump_start = pd.Timestamp(event["jump_start"])
        base = {
            "event_id": event_id,
            "jump_start": jump_start,
            "cross_asset_status": "ok",
            "top_cross_asset_driver": "",
            "hawkes_target_dimension": f"xau_{event.get('direction', '')}",
            "hawkes_intensity_ratio": np.nan,
            "hawkes_probability_15m": np.nan,
            "hawkes_probability_60m": np.nan,
            "leading_cross_asset_events": "",
            "simultaneous_cross_asset_events": "",
            "cross_asset_correlation_summary": _correlation_summary(lead_lag_correlations),
            "blocked_reason": "",
        }
        if shock_events.empty:
            base["cross_asset_status"] = "blocked_missing_shock_events"
            base["blocked_reason"] = "No cross-asset shock events are available."
            rows.append(base)
            continue

        shocks = shock_events.copy()
        shocks["event_time"] = pd.to_datetime(shocks["event_time"], utc=True, errors="coerce")
        shocks = shocks[shocks["asset"].astype(str) != TARGET_ASSET]
        prior = shocks[
            (shocks["event_time"] < jump_start)
            & (shocks["event_time"] >= jump_start - pd.Timedelta(minutes=prior_window_minutes))
        ].sort_values("event_time", ascending=False)
        simultaneous = shocks[
            (shocks["event_time"] <= jump_start)
            & (shocks["event_time"] + pd.Timedelta(minutes=bar_minutes) > jump_start)
        ].sort_values("event_time", ascending=False)
        base["leading_cross_asset_events"] = _format_event_list(prior, jump_start)
        base["simultaneous_cross_asset_events"] = _format_event_list(simultaneous, jump_start)

        if not hawkes_by_event.empty and event_id in hawkes_by_event.index:
            hawkes = hawkes_by_event.loc[event_id]
            for col in [
                "cross_asset_status",
                "top_cross_asset_driver",
                "hawkes_target_dimension",
                "hawkes_intensity_ratio",
                "hawkes_probability_15m",
                "hawkes_probability_60m",
                "blocked_reason",
            ]:
                if col in hawkes and str(hawkes.get(col, "")) != "":
                    base[col] = hawkes.get(col)

        if not base["top_cross_asset_driver"]:
            if not prior.empty:
                base["top_cross_asset_driver"] = str(prior.iloc[0]["dimension"])
            elif not simultaneous.empty:
                base["top_cross_asset_driver"] = f"simultaneous:{simultaneous.iloc[0]['dimension']}"
        rows.append(base)
    return pd.DataFrame(rows, columns=JUMP_CONTEXT_COLUMNS)


def enrich_explanations_with_cross_asset(
    jump_explanations: pd.DataFrame | None,
    jump_cross_asset_context: pd.DataFrame | None,
) -> pd.DataFrame | None:
    """Merge optional cross-asset columns into explanation rows."""

    if jump_explanations is None:
        return None
    out = jump_explanations.copy()
    for col in EXPLANATION_CROSS_ASSET_COLUMNS:
        if col not in out.columns:
            out[col] = "" if col not in {"hawkes_intensity_ratio", "hawkes_probability_15m", "hawkes_probability_60m"} else np.nan
    if (
        jump_cross_asset_context is None
        or jump_cross_asset_context.empty
        or "event_id" not in jump_cross_asset_context
    ):
        return out

    context_cols = ["event_id", *EXPLANATION_CROSS_ASSET_COLUMNS]
    context = jump_cross_asset_context[[col for col in context_cols if col in jump_cross_asset_context]].copy()
    out = out.drop(columns=[col for col in EXPLANATION_CROSS_ASSET_COLUMNS if col in out.columns])
    out = out.merge(context, on="event_id", how="left")
    for col in EXPLANATION_CROSS_ASSET_COLUMNS:
        if col not in out.columns:
            out[col] = "" if col not in {"hawkes_intensity_ratio", "hawkes_probability_15m", "hawkes_probability_60m"} else np.nan
    return out


def blocked_cross_asset_frame(columns: list[str], reason: str) -> pd.DataFrame:
    """Build a one-row blocked frame for a cross-asset output."""

    return _blocked_frame(columns, "blocked_missing_cross_asset_inputs", reason)


def _return_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.endswith("_return_bps")]


def _asset_from_return_col(col: str) -> str:
    return col[: -len("_return_bps")]


def _panel_step_minutes(return_panel: pd.DataFrame) -> float:
    value = return_panel.attrs.get("step_minutes")
    if value is not None and np.isfinite(value) and value > 0:
        return float(value)
    if "bar_time" not in return_panel or len(return_panel) < 2:
        return 15.0
    diffs = (
        pd.to_datetime(return_panel["bar_time"], utc=True, errors="coerce")
        .dropna()
        .sort_values()
        .diff()
        .dropna()
        .dt.total_seconds()
        / 60.0
    )
    if diffs.empty:
        return 15.0
    return float(diffs.median())


def _lag_relation(lag_minutes: int) -> str:
    if lag_minutes > 0:
        return "factor_leads_target"
    if lag_minutes < 0:
        return "target_leads_factor"
    return "simultaneous"


def _future_any(target_now: pd.Series, bars: int) -> pd.Series:
    future = pd.Series(False, index=target_now.index, dtype=bool)
    for offset in range(1, bars + 1):
        shifted = target_now.shift(-offset, fill_value=False).astype(bool)
        future = future | shifted
    if bars > 0:
        future = future.astype(object)
        future.iloc[-bars:] = np.nan
    return future


def _correlation_summary(lead_lag_correlations: pd.DataFrame) -> str:
    if lead_lag_correlations is None or lead_lag_correlations.empty:
        return "No cross-asset lead-lag correlations available."
    ok = lead_lag_correlations[lead_lag_correlations["status"].astype(str).eq("ok")].copy()
    if ok.empty:
        return "No finite cross-asset lead-lag correlations available."
    parts: list[str] = []
    for factor in sorted(ok["factor_asset"].dropna().astype(str).unique()):
        subset = ok[ok["factor_asset"].astype(str).eq(factor)]
        zero = subset[subset["lag_minutes"].astype(float).eq(0)]
        best = subset.loc[subset["correlation"].abs().idxmax()] if not subset.empty else None
        zero_corr = zero.iloc[0]["correlation"] if not zero.empty else np.nan
        best_lag = best["lag_minutes"] if best is not None else np.nan
        best_corr = best["correlation"] if best is not None else np.nan
        parts.append(
            f"{factor}: zero_lag={_fmt_float(zero_corr)}, best_lag={_fmt_float(best_lag, 0)}m corr={_fmt_float(best_corr)}"
        )
    return "; ".join(parts)


def _format_event_list(events: pd.DataFrame, jump_start: pd.Timestamp, max_items: int = 5) -> str:
    if events.empty:
        return ""
    parts: list[str] = []
    for _, event in events.head(max_items).iterrows():
        minutes = (jump_start - pd.Timestamp(event["event_time"])).total_seconds() / 60.0
        parts.append(
            f"{event['dimension']}@{pd.Timestamp(event['event_time']).isoformat()} "
            f"({_fmt_float(event['return_bps'])}bps, {minutes:.0f}m before)"
        )
    return " | ".join(parts)


def _fmt_float(value: object, digits: int = 3) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "nan"
    if not math.isfinite(number):
        return "nan"
    return f"{number:.{digits}f}"


def _blocked_frame(columns: list[str], status: str, reason: str) -> pd.DataFrame:
    row = {col: "" for col in columns}
    if "status" in row:
        row["status"] = status
    if "cross_asset_status" in row:
        row["cross_asset_status"] = status
    if "blocked_reason" in row:
        row["blocked_reason"] = reason
    return pd.DataFrame([row], columns=columns)
