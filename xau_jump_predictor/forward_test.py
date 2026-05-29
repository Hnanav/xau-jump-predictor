"""Walk-forward validation for XAU jump predictions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .assets import REQUIRED_ASSETS, build_aligned_return_panel, load_assets_dir
from .cross_asset import (
    SHOCK_EVENT_COLUMNS,
    build_conditional_shock_probabilities,
)
from .hawkes import HawkesConfig, fit_directional_hawkes
from .xau_jump_prediction import (
    build_xau_source_event_predictions,
)


FORWARD_PREDICTION_COLUMNS = [
    "status",
    "fold_start",
    "train_start",
    "train_end",
    "train_rows",
    "train_shock_events",
    "signal_available_at",
    "source_event_time",
    "source_asset",
    "source_direction",
    "source_dimension",
    "horizon_minutes",
    "xau_jump_probability",
    "xau_up_probability",
    "xau_down_probability",
    "predicted_direction",
    "is_actionable",
    "actionable_direction",
    "probability_threshold",
    "probability_gate_passed",
    "regime_gate_passed",
    "filter_reason",
    "direction_edge",
    "matched_xau_event_time",
    "actual_direction",
    "hit_any",
    "hit_direction",
    "lead_time_minutes",
    "base_jump_probability",
    "conditional_jump_probability",
    "conditional_up_probability",
    "conditional_down_probability",
    "conditional_uplift_ratio",
    "hawkes_jump_probability",
    "hawkes_up_probability",
    "hawkes_down_probability",
    "top_hawkes_driver",
    "hawkes_validation_supported",
    "regime_label",
    "regime_top_asset",
    "regime_top_relation",
    "regime_top_correlation",
    "regime_top_long_correlation",
    "regime_top_sign_stable",
    "regime_is_tradeable",
    "regime_filter_reason",
    "source_regime_relation",
    "source_regime_correlation",
    "source_regime_long_correlation",
    "source_regime_sign_stable",
    "source_regime_influence_score",
    "blocked_reason",
]

FORWARD_ACTUAL_COLUMNS = [
    "xau_event_id",
    "fold_start",
    "xau_event_time",
    "xau_event_available_at",
    "actual_direction",
    "return_bps",
    "abs_return_bps",
    "threshold_bps",
    "was_predicted",
    "earliest_signal_time",
    "earliest_lead_time_minutes",
    "horizon_minutes",
    "source_dimension",
    "source_asset",
    "source_direction",
    "prediction_probability",
    "regime_label",
]

METRICS_BY_HORIZON_COLUMNS = [
    "horizon_minutes",
    "actionable_predictions",
    "true_positives",
    "false_positives",
    "hit_any_predictions",
    "actual_jumps",
    "predicted_actual_jumps",
    "missed_actual_jumps",
    "precision",
    "recall",
    "direction_accuracy_when_jump",
]

LEAD_TIME_SUMMARY_COLUMNS = [
    "horizon_minutes",
    "source_dimension",
    "regime_label",
    "predicted_actual_jumps",
    "median_lead_time_minutes",
    "p25_lead_time_minutes",
    "p75_lead_time_minutes",
    "max_lead_time_minutes",
]


@dataclass(frozen=True)
class ForwardTestConfig:
    assets_dir: str | Path | None = "data/assets"
    target_asset: str = "xau"
    required_assets: tuple[str, ...] = REQUIRED_ASSETS
    train_mode: str = "expanding"
    warmup_days: int = 45
    refit_frequency: str = "daily"
    asset_shock_quantile: float = 0.99
    horizons_minutes: tuple[int, ...] = (15, 30, 60, 120)
    rolling_window_bars: int = 96
    long_regime_window_bars: int = 384
    min_regime_abs_corr: float = 0.40
    max_lag_minutes: int = 60
    probability_gate_quantile: float = 0.95
    probability_threshold_sample: int = 500
    hawkes_half_lives_minutes: tuple[int, ...] = (15,)
    hawkes_validation_fraction: float = 0.30
    hawkes_spectral_radius_cap: float = 0.95
    hawkes_min_total_events: int = 16
    direction_edge_threshold: float = 0.04


@dataclass
class ForwardTestResult:
    asset_coverage: pd.DataFrame
    forward_predictions: pd.DataFrame
    forward_actual_jumps: pd.DataFrame
    forward_metrics_by_horizon: pd.DataFrame
    forward_lead_time_summary: pd.DataFrame


def run_forward_test(config: ForwardTestConfig | None = None) -> ForwardTestResult:
    """Run an expanding-window historical forward test on 15-minute assets."""

    config = config or ForwardTestConfig()
    if config.train_mode != "expanding":
        raise ValueError("Only train_mode='expanding' is supported in v1.")
    if config.refit_frequency != "daily":
        raise ValueError("Only refit_frequency='daily' is supported in v1.")
    if config.warmup_days < 1:
        raise ValueError("warmup_days must be at least 1.")
    if not 0.0 < config.probability_gate_quantile < 1.0:
        raise ValueError("probability_gate_quantile must be between 0 and 1.")

    assets, asset_coverage = load_assets_dir(
        config.assets_dir,
        required_assets=config.required_assets,
    )
    missing = sorted(set(config.required_assets) - set(assets))
    if missing:
        reason = f"Missing required cross-asset feeds: {', '.join(missing)}."
        return _blocked_result(asset_coverage, reason)

    return_panel = build_aligned_return_panel(assets, base_asset=config.target_asset)
    if return_panel.empty:
        return _blocked_result(asset_coverage, "No aligned cross-asset return rows could be built.")

    available_panel = _available_time_panel(return_panel)
    prediction_parts: list[pd.DataFrame] = []
    actual_parts: list[pd.DataFrame] = []
    actual_counter = 1
    for fold_start in _daily_fold_starts(available_panel, config.warmup_days):
        fold_end = fold_start + pd.Timedelta(days=1)
        train_panel = available_panel[available_panel["bar_time"] < fold_start].copy()
        test_panel = available_panel[
            (available_panel["bar_time"] >= fold_start)
            & (available_panel["bar_time"] < fold_end)
        ].copy()
        if train_panel.empty or test_panel.empty:
            continue

        thresholds = _shock_thresholds(
            train_panel,
            shock_quantile=config.asset_shock_quantile,
        )
        train_shocks = _build_shock_events_from_thresholds(train_panel, thresholds)
        test_shocks = _build_shock_events_from_thresholds(test_panel, thresholds)
        test_source_shocks = test_shocks[
            test_shocks["asset"].astype(str).ne(config.target_asset)
        ].copy()
        test_xau_shocks = test_shocks[
            test_shocks["asset"].astype(str).eq(config.target_asset)
        ].copy()

        actual_rows, actual_counter = _actual_jump_rows(
            test_xau_shocks,
            fold_start,
            actual_counter,
        )
        if not actual_rows.empty:
            actual_parts.append(actual_rows)
        if test_source_shocks.empty:
            continue

        conditional = build_conditional_shock_probabilities(
            train_shocks,
            train_panel,
            target_asset=config.target_asset,
            horizons_minutes=tuple(config.horizons_minutes),
        )
        hawkes_result = fit_directional_hawkes(
            train_shocks,
            pd.Timestamp(train_panel["bar_time"].min()),
            pd.Timestamp(train_panel["bar_time"].max()),
            HawkesConfig(
                half_lives_minutes=tuple(config.hawkes_half_lives_minutes),
                validation_fraction=config.hawkes_validation_fraction,
                spectral_radius_cap=config.hawkes_spectral_radius_cap,
                min_total_events=config.hawkes_min_total_events,
            ),
        )
        train_source_shocks = train_shocks[
            train_shocks["asset"].astype(str).ne(config.target_asset)
        ].sort_values("event_time")
        if config.probability_threshold_sample > 0:
            train_source_shocks = train_source_shocks.tail(
                int(config.probability_threshold_sample)
            )
        threshold_predictions = build_xau_source_event_predictions(
            train_source_shocks,
            train_shocks,
            conditional,
            hawkes_result.model,
            None,
            target_asset=config.target_asset,
            horizons_minutes=tuple(config.horizons_minutes),
            direction_edge_threshold=config.direction_edge_threshold,
            probability_thresholds=None,
        )
        probability_thresholds = _probability_thresholds_from_train_predictions(
            threshold_predictions,
            horizons_minutes=tuple(config.horizons_minutes),
            quantile=config.probability_gate_quantile,
        )
        history_for_scoring = pd.concat(
            [
                train_shocks,
                test_xau_shocks,
            ],
            ignore_index=True,
        )
        predictions = build_xau_source_event_predictions(
            test_source_shocks,
            history_for_scoring,
            conditional,
            hawkes_result.model,
            None,
            target_asset=config.target_asset,
            horizons_minutes=tuple(config.horizons_minutes),
            direction_edge_threshold=config.direction_edge_threshold,
            return_panel_for_regime=available_panel,
            probability_thresholds=probability_thresholds,
            short_regime_window_bars=config.rolling_window_bars,
            long_regime_window_bars=config.long_regime_window_bars,
            max_lag_minutes=config.max_lag_minutes,
            min_regime_abs_corr=config.min_regime_abs_corr,
        )
        if predictions.empty:
            continue
        predictions["fold_start"] = fold_start
        predictions["train_start"] = train_panel["bar_time"].min()
        predictions["train_end"] = train_panel["bar_time"].max()
        predictions["train_rows"] = int(len(train_panel))
        predictions["train_shock_events"] = int(len(train_shocks))
        predictions["signal_available_at"] = pd.to_datetime(
            predictions["prediction_time"],
            utc=True,
            errors="coerce",
        )
        prediction_parts.append(predictions)

    forward_predictions = (
        pd.concat(prediction_parts, ignore_index=True)
        if prediction_parts
        else pd.DataFrame(columns=FORWARD_PREDICTION_COLUMNS)
    )
    forward_actual_jumps = (
        pd.concat(actual_parts, ignore_index=True)
        if actual_parts
        else pd.DataFrame(columns=FORWARD_ACTUAL_COLUMNS)
    )
    forward_predictions = match_forward_predictions(
        forward_predictions,
        forward_actual_jumps,
    )
    forward_actual_jumps = build_forward_actual_jumps(
        forward_actual_jumps,
        forward_predictions,
    )
    metrics = build_forward_metrics_by_horizon(
        forward_predictions,
        forward_actual_jumps,
        horizons_minutes=tuple(config.horizons_minutes),
    )
    lead_time = build_forward_lead_time_summary(forward_actual_jumps)
    return ForwardTestResult(
        asset_coverage=asset_coverage,
        forward_predictions=forward_predictions,
        forward_actual_jumps=forward_actual_jumps,
        forward_metrics_by_horizon=metrics,
        forward_lead_time_summary=lead_time,
    )


def match_forward_predictions(
    predictions: pd.DataFrame,
    actual_jumps: pd.DataFrame,
) -> pd.DataFrame:
    """Attach future XAU jump outcomes to each prediction row."""

    if predictions is None or predictions.empty:
        return pd.DataFrame(columns=FORWARD_PREDICTION_COLUMNS)

    actuals = actual_jumps.copy() if actual_jumps is not None else pd.DataFrame()
    if not actuals.empty:
        actuals["xau_event_available_at"] = pd.to_datetime(
            actuals["xau_event_available_at"],
            utc=True,
            errors="coerce",
        )
        actuals = actuals.dropna(subset=["xau_event_available_at"]).sort_values(
            "xau_event_available_at"
        )

    rows: list[dict[str, object]] = []
    for _, prediction in predictions.iterrows():
        row = prediction.to_dict()
        signal_time = pd.Timestamp(row.get("signal_available_at", row.get("prediction_time")))
        horizon = int(row.get("horizon_minutes", 0))
        horizon_end = signal_time + pd.Timedelta(minutes=horizon)
        direction = str(row.get("predicted_direction", "") or "")
        candidates = pd.DataFrame()
        if not actuals.empty and horizon > 0:
            candidates = actuals[
                (actuals["xau_event_available_at"] > signal_time)
                & (actuals["xau_event_available_at"] <= horizon_end)
            ].copy()

        any_match = candidates.iloc[0] if not candidates.empty else None
        direction_match = None
        if direction in {"up", "down"} and not candidates.empty:
            direction_candidates = candidates[candidates["actual_direction"].astype(str).eq(direction)]
            if not direction_candidates.empty:
                direction_match = direction_candidates.iloc[0]

        selected = direction_match if direction_match is not None else any_match
        row["matched_xau_event_time"] = (
            selected["xau_event_available_at"] if selected is not None else pd.NaT
        )
        row["actual_direction"] = selected["actual_direction"] if selected is not None else ""
        row["hit_any"] = any_match is not None
        row["hit_direction"] = direction_match is not None
        row["lead_time_minutes"] = (
            (
                pd.Timestamp(direction_match["xau_event_available_at"]) - signal_time
            ).total_seconds()
            / 60.0
            if direction_match is not None
            else np.nan
        )
        rows.append(row)

    out = pd.DataFrame(rows)
    for col in FORWARD_PREDICTION_COLUMNS:
        if col not in out:
            out[col] = "" if col not in _NUMERIC_FORWARD_COLUMNS else np.nan
    return out[FORWARD_PREDICTION_COLUMNS]


def build_forward_actual_jumps(
    actual_jumps: pd.DataFrame,
    scored_predictions: pd.DataFrame,
) -> pd.DataFrame:
    """Attach earliest valid correct signal to each actual XAU jump."""

    if actual_jumps is None or actual_jumps.empty:
        return pd.DataFrame(columns=FORWARD_ACTUAL_COLUMNS)

    predictions = scored_predictions.copy() if scored_predictions is not None else pd.DataFrame()
    if not predictions.empty:
        predictions["matched_xau_event_time"] = pd.to_datetime(
            predictions["matched_xau_event_time"],
            utc=True,
            errors="coerce",
        )
        predictions["signal_available_at"] = pd.to_datetime(
            predictions["signal_available_at"],
            utc=True,
            errors="coerce",
        )
        predictions = predictions[
            predictions["hit_direction"].fillna(False).astype(bool)
            & _actionable_mask(predictions)
        ]

    rows: list[dict[str, object]] = []
    for _, actual in actual_jumps.iterrows():
        event_time = pd.Timestamp(actual["xau_event_available_at"])
        matches = pd.DataFrame()
        if not predictions.empty:
            matches = predictions[predictions["matched_xau_event_time"].eq(event_time)].copy()
        if matches.empty:
            row = actual.to_dict()
            row.update(
                {
                    "was_predicted": False,
                    "earliest_signal_time": pd.NaT,
                    "earliest_lead_time_minutes": np.nan,
                    "horizon_minutes": np.nan,
                    "source_dimension": "",
                    "source_asset": "",
                    "source_direction": "",
                    "prediction_probability": np.nan,
                    "regime_label": "",
                }
            )
            rows.append(row)
            continue
        matches = matches.sort_values(
            ["signal_available_at", "xau_jump_probability"],
            ascending=[True, False],
        )
        earliest = matches.iloc[0]
        row = actual.to_dict()
        row.update(
            {
                "was_predicted": True,
                "earliest_signal_time": earliest["signal_available_at"],
                "earliest_lead_time_minutes": (
                    event_time - pd.Timestamp(earliest["signal_available_at"])
                ).total_seconds()
                / 60.0,
                "horizon_minutes": int(earliest["horizon_minutes"]),
                "source_dimension": earliest.get("source_dimension", ""),
                "source_asset": earliest.get("source_asset", ""),
                "source_direction": earliest.get("source_direction", ""),
                "prediction_probability": earliest.get("xau_jump_probability", np.nan),
                "regime_label": earliest.get("regime_label", ""),
            }
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    for col in FORWARD_ACTUAL_COLUMNS:
        if col not in out:
            out[col] = "" if col not in _NUMERIC_ACTUAL_COLUMNS else np.nan
    return out[FORWARD_ACTUAL_COLUMNS]


def build_forward_metrics_by_horizon(
    scored_predictions: pd.DataFrame,
    actual_jumps: pd.DataFrame,
    horizons_minutes: tuple[int, ...],
) -> pd.DataFrame:
    """Aggregate signal precision/recall by prediction horizon."""

    rows: list[dict[str, object]] = []
    actual_count = 0 if actual_jumps is None else int(len(actual_jumps))
    for horizon in horizons_minutes:
        subset = (
            scored_predictions[
                pd.to_numeric(scored_predictions["horizon_minutes"], errors="coerce").eq(int(horizon))
            ].copy()
            if scored_predictions is not None and not scored_predictions.empty
            else pd.DataFrame()
        )
        actionable = (
            _actionable_mask(subset)
            if not subset.empty
            else pd.Series(dtype=bool)
        )
        actionable_count = int(actionable.sum()) if not subset.empty else 0
        hit_direction = (
            subset["hit_direction"].fillna(False).astype(bool)
            if not subset.empty
            else pd.Series(dtype=bool)
        )
        hit_any = (
            subset["hit_any"].fillna(False).astype(bool)
            if not subset.empty
            else pd.Series(dtype=bool)
        )
        true_positives = int((actionable & hit_direction).sum()) if not subset.empty else 0
        hit_any_predictions = int((actionable & hit_any).sum()) if not subset.empty else 0
        predicted_actual_jumps = (
            int(
                subset.loc[actionable & hit_direction, "matched_xau_event_time"]
                .dropna()
                .nunique()
            )
            if not subset.empty
            else 0
        )
        false_positives = actionable_count - true_positives
        missed = max(actual_count - predicted_actual_jumps, 0)
        rows.append(
            {
                "horizon_minutes": int(horizon),
                "actionable_predictions": actionable_count,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "hit_any_predictions": hit_any_predictions,
                "actual_jumps": actual_count,
                "predicted_actual_jumps": predicted_actual_jumps,
                "missed_actual_jumps": missed,
                "precision": _safe_div(true_positives, actionable_count),
                "recall": _safe_div(predicted_actual_jumps, actual_count),
                "direction_accuracy_when_jump": _safe_div(true_positives, hit_any_predictions),
            }
        )
    return pd.DataFrame(rows, columns=METRICS_BY_HORIZON_COLUMNS)


def _actionable_mask(frame: pd.DataFrame) -> pd.Series:
    if frame is None or frame.empty:
        return pd.Series(dtype=bool)
    if "is_actionable" in frame:
        values = frame["is_actionable"]
        if values.dtype == bool:
            return values.fillna(False)
        return values.astype(str).str.lower().isin(["true", "1", "yes"])
    if "predicted_direction" in frame:
        return frame["predicted_direction"].astype(str).isin(["up", "down"])
    return pd.Series(True, index=frame.index)


def build_forward_lead_time_summary(actual_jumps: pd.DataFrame) -> pd.DataFrame:
    """Summarize earliest correct-signal lead time by horizon/source/regime."""

    if actual_jumps is None or actual_jumps.empty:
        return pd.DataFrame(columns=LEAD_TIME_SUMMARY_COLUMNS)
    predicted = actual_jumps[actual_jumps["was_predicted"].fillna(False).astype(bool)].copy()
    if predicted.empty:
        return pd.DataFrame(columns=LEAD_TIME_SUMMARY_COLUMNS)
    predicted["horizon_minutes"] = pd.to_numeric(predicted["horizon_minutes"], errors="coerce")
    predicted["earliest_lead_time_minutes"] = pd.to_numeric(
        predicted["earliest_lead_time_minutes"],
        errors="coerce",
    )
    rows = []
    for keys, group in predicted.groupby(
        ["horizon_minutes", "source_dimension", "regime_label"],
        dropna=False,
    ):
        horizon, source_dimension, regime_label = keys
        lead = group["earliest_lead_time_minutes"].dropna()
        if lead.empty:
            continue
        rows.append(
            {
                "horizon_minutes": int(horizon) if pd.notna(horizon) else np.nan,
                "source_dimension": source_dimension,
                "regime_label": regime_label,
                "predicted_actual_jumps": int(len(lead)),
                "median_lead_time_minutes": float(lead.median()),
                "p25_lead_time_minutes": float(lead.quantile(0.25)),
                "p75_lead_time_minutes": float(lead.quantile(0.75)),
                "max_lead_time_minutes": float(lead.max()),
            }
        )
    return pd.DataFrame(rows, columns=LEAD_TIME_SUMMARY_COLUMNS)


def write_forward_test_outputs(
    out_dir: str | Path,
    result: ForwardTestResult,
) -> dict[str, Path]:
    """Write forward-test CSVs and Markdown summary."""

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "forward_predictions": out_path / "forward_predictions.csv",
        "forward_actual_jumps": out_path / "forward_actual_jumps.csv",
        "forward_metrics_by_horizon": out_path / "forward_metrics_by_horizon.csv",
        "forward_lead_time_summary": out_path / "forward_lead_time_summary.csv",
        "summary": out_path / "forward_test_summary.md",
    }
    result.forward_predictions.to_csv(outputs["forward_predictions"], index=False)
    result.forward_actual_jumps.to_csv(outputs["forward_actual_jumps"], index=False)
    result.forward_metrics_by_horizon.to_csv(outputs["forward_metrics_by_horizon"], index=False)
    result.forward_lead_time_summary.to_csv(outputs["forward_lead_time_summary"], index=False)
    outputs["summary"].write_text(build_forward_test_summary(result), encoding="utf-8")
    return outputs


def build_forward_test_summary(result: ForwardTestResult) -> str:
    """Build a compact Markdown summary for forward-test outputs."""

    lines = [
        "# XAU Jump Forward Test",
        "",
        "Walk-forward historical validation using only past data for each test day.",
        "",
        "## Headline Metrics",
        "",
    ]
    lines.extend(_markdown_table(result.forward_metrics_by_horizon))
    lines.extend(["", "## Earliest Lead Time By Source", ""])
    lines.extend(_markdown_table(result.forward_lead_time_summary.head(20)))
    lines.extend(["", "## Actual Jump Coverage", ""])
    total_actual = int(len(result.forward_actual_jumps))
    predicted = (
        int(result.forward_actual_jumps["was_predicted"].fillna(False).astype(bool).sum())
        if not result.forward_actual_jumps.empty
        else 0
    )
    lines.append(f"- Actual XAU jumps: `{total_actual}`")
    lines.append(f"- Actual XAU jumps with an earlier correct directional signal: `{predicted}`")
    if not result.forward_predictions.empty:
        actionable = int(_actionable_mask(result.forward_predictions).sum())
        lines.append(f"- Raw prediction rows: `{len(result.forward_predictions)}`")
        lines.append(f"- Actionable prediction rows after gates: `{actionable}`")
        filter_counts = (
            result.forward_predictions["filter_reason"]
            .fillna("")
            .astype(str)
            .replace("", "passed")
            .value_counts()
            .head(8)
            .reset_index()
        )
        filter_counts.columns = ["filter_reason", "rows"]
        lines.extend(["", "## Gate Audit", ""])
        lines.extend(_markdown_table(filter_counts))
    if predicted:
        lead = pd.to_numeric(
            result.forward_actual_jumps["earliest_lead_time_minutes"],
            errors="coerce",
        ).dropna()
        lines.append(f"- Median earliest lead time: `{lead.median():.1f}` minutes")
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Shock timestamps are shifted to available time, equivalent to 15-minute bar close.",
            "- `unclear` predictions are abstentions and do not count as correct directional signals.",
            "- This validates signal timing and direction only; it does not model execution or P&L.",
            "",
        ]
    )
    return "\n".join(lines)


def _available_time_panel(return_panel: pd.DataFrame) -> pd.DataFrame:
    step = float(return_panel.attrs.get("step_minutes", 15.0))
    out = return_panel.copy()
    out["raw_bar_time"] = pd.to_datetime(out["bar_time"], utc=True, errors="coerce")
    out["bar_time"] = out["raw_bar_time"] + pd.Timedelta(minutes=step)
    out = out.dropna(subset=["bar_time"]).reset_index(drop=True)
    out.attrs["step_minutes"] = step
    out.attrs["base_asset"] = return_panel.attrs.get("base_asset", "xau")
    return out


def _daily_fold_starts(panel: pd.DataFrame, warmup_days: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(panel["bar_time"].min()) + pd.Timedelta(days=warmup_days)
    first_fold = start.ceil("D")
    last_fold = pd.Timestamp(panel["bar_time"].max()).floor("D")
    if first_fold > last_fold:
        return pd.DatetimeIndex([], tz="UTC")
    return pd.date_range(first_fold, last_fold, freq="D", tz="UTC")


def _shock_thresholds(return_panel: pd.DataFrame, shock_quantile: float) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    for col in _return_columns(return_panel):
        asset = col[: -len("_return_bps")]
        values = return_panel[col].abs().replace([np.inf, -np.inf], np.nan).dropna()
        if values.empty:
            continue
        threshold = float(values.quantile(shock_quantile))
        if math.isfinite(threshold) and threshold > 0:
            thresholds[asset] = threshold
    return thresholds


def _probability_thresholds_from_train_predictions(
    predictions: pd.DataFrame,
    horizons_minutes: tuple[int, ...],
    quantile: float,
) -> dict[int, float]:
    thresholds: dict[int, float] = {}
    for horizon in horizons_minutes:
        if predictions is None or predictions.empty:
            thresholds[int(horizon)] = np.nan
            continue
        subset = predictions[
            pd.to_numeric(predictions["horizon_minutes"], errors="coerce").eq(int(horizon))
        ]
        probabilities = pd.to_numeric(
            subset.get("xau_jump_probability", pd.Series(dtype=float)),
            errors="coerce",
        ).replace([np.inf, -np.inf], np.nan).dropna()
        thresholds[int(horizon)] = (
            float(probabilities.quantile(quantile)) if not probabilities.empty else np.nan
        )
    return thresholds


def _build_shock_events_from_thresholds(
    return_panel: pd.DataFrame,
    thresholds: dict[str, float],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for col in _return_columns(return_panel):
        asset = col[: -len("_return_bps")]
        threshold = thresholds.get(asset)
        if threshold is None or not math.isfinite(threshold) or threshold <= 0:
            continue
        shocks = return_panel[return_panel[col].abs() >= threshold][
            ["bar_time", "raw_bar_time", col]
        ].dropna(subset=["bar_time", col])
        for _, row in shocks.iterrows():
            value = float(row[col])
            direction = "up" if value > 0 else "down"
            rows.append(
                {
                    "status": "ok",
                    "event_time": row["bar_time"],
                    "raw_event_time": row.get("raw_bar_time", row["bar_time"]),
                    "asset": asset,
                    "direction": direction,
                    "dimension": f"{asset}_{direction}",
                    "return_bps": value,
                    "abs_return_bps": abs(value),
                    "threshold_bps": threshold,
                    "blocked_reason": "",
                }
            )
    if not rows:
        return pd.DataFrame(columns=[*SHOCK_EVENT_COLUMNS, "raw_event_time"])
    return pd.DataFrame(rows).sort_values(["event_time", "dimension"]).reset_index(drop=True)


def _actual_jump_rows(
    xau_shocks: pd.DataFrame,
    fold_start: pd.Timestamp,
    start_counter: int,
) -> tuple[pd.DataFrame, int]:
    rows: list[dict[str, object]] = []
    counter = start_counter
    for _, shock in xau_shocks.sort_values("event_time").iterrows():
        rows.append(
            {
                "xau_event_id": f"xau_actual_{counter:06d}",
                "fold_start": fold_start,
                "xau_event_time": shock.get("raw_event_time", shock["event_time"]),
                "xau_event_available_at": shock["event_time"],
                "actual_direction": shock["direction"],
                "return_bps": shock["return_bps"],
                "abs_return_bps": shock["abs_return_bps"],
                "threshold_bps": shock["threshold_bps"],
                "was_predicted": False,
                "earliest_signal_time": pd.NaT,
                "earliest_lead_time_minutes": np.nan,
                "horizon_minutes": np.nan,
                "source_dimension": "",
                "source_asset": "",
                "source_direction": "",
                "prediction_probability": np.nan,
                "regime_label": "",
            }
        )
        counter += 1
    return pd.DataFrame(rows, columns=FORWARD_ACTUAL_COLUMNS), counter


def _blocked_result(asset_coverage: pd.DataFrame, reason: str) -> ForwardTestResult:
    prediction = {col: "" for col in FORWARD_PREDICTION_COLUMNS}
    prediction.update({"status": "blocked_missing_cross_asset_inputs", "blocked_reason": reason})
    return ForwardTestResult(
        asset_coverage=asset_coverage,
        forward_predictions=pd.DataFrame([prediction], columns=FORWARD_PREDICTION_COLUMNS),
        forward_actual_jumps=pd.DataFrame(columns=FORWARD_ACTUAL_COLUMNS),
        forward_metrics_by_horizon=pd.DataFrame(columns=METRICS_BY_HORIZON_COLUMNS),
        forward_lead_time_summary=pd.DataFrame(columns=LEAD_TIME_SUMMARY_COLUMNS),
    )


def _return_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.endswith("_return_bps")]


def _safe_div(numerator: int, denominator: int) -> float:
    return float(numerator) / float(denominator) if denominator else np.nan


def _markdown_table(df: pd.DataFrame) -> list[str]:
    if df is None or df.empty:
        return ["No rows."]
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if isinstance(value, float):
                values.append("" if pd.isna(value) else f"{value:.4g}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


_NUMERIC_FORWARD_COLUMNS = {
    "train_rows",
    "train_shock_events",
    "horizon_minutes",
    "xau_jump_probability",
    "xau_up_probability",
    "xau_down_probability",
    "probability_threshold",
    "direction_edge",
    "lead_time_minutes",
    "base_jump_probability",
    "conditional_jump_probability",
    "conditional_up_probability",
    "conditional_down_probability",
    "conditional_uplift_ratio",
    "hawkes_jump_probability",
    "hawkes_up_probability",
    "hawkes_down_probability",
    "regime_top_correlation",
    "regime_top_long_correlation",
    "source_regime_correlation",
    "source_regime_long_correlation",
    "source_regime_influence_score",
}

_NUMERIC_ACTUAL_COLUMNS = {
    "return_bps",
    "abs_return_bps",
    "threshold_bps",
    "earliest_lead_time_minutes",
    "horizon_minutes",
    "prediction_probability",
}
