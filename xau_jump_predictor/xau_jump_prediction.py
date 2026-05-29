"""Standalone cross-asset module for predicting future XAU jump risk."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import pandas as pd

from .assets import REQUIRED_ASSETS, build_aligned_return_panel, load_assets_dir
from .cross_asset import (
    CONDITIONAL_COLUMNS,
    CORRELATION_COLUMNS,
    LEAD_LAG_COLUMNS,
    SHOCK_EVENT_COLUMNS,
    blocked_cross_asset_frame,
    build_asset_return_correlations,
    build_asset_shock_events,
    build_conditional_shock_probabilities,
    build_lead_lag_correlations,
)
from .hawkes import (
    HAWKES_EXCITATION_COLUMNS,
    HAWKES_FIT_COLUMNS,
    HawkesConfig,
    HawkesModel,
    fit_directional_hawkes,
    score_hawkes_targets,
)


XAU_JUMP_REGIME_COLUMNS = [
    "status",
    "as_of",
    "target_asset",
    "factor_asset",
    "short_window_bars",
    "long_window_bars",
    "rolling_window_bars",
    "observations",
    "rolling_correlation",
    "short_correlation",
    "long_correlation",
    "correlation_sign_stable",
    "best_predictive_lag_minutes",
    "best_predictive_lag_correlation",
    "relation",
    "influence_score",
    "rank",
    "regime_label",
    "regime_is_tradeable",
    "regime_filter_reason",
    "blocked_reason",
]

XAU_JUMP_PREDICTION_COLUMNS = [
    "status",
    "prediction_type",
    "prediction_time",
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


@dataclass(frozen=True)
class XauJumpPredictionConfig:
    assets_dir: str | Path | None = "data/assets"
    target_asset: str = "xau"
    required_assets: tuple[str, ...] = REQUIRED_ASSETS
    asset_shock_quantile: float = 0.99
    horizons_minutes: tuple[int, ...] = (15, 30, 60, 120)
    rolling_window_bars: int = 96
    long_regime_window_bars: int = 384
    min_regime_abs_corr: float = 0.30
    max_lag_minutes: int = 120
    recent_source_events: int = 30
    hawkes_half_lives_minutes: tuple[int, ...] = (15, 30, 60, 120)
    hawkes_validation_fraction: float = 0.30
    hawkes_spectral_radius_cap: float = 0.95
    hawkes_min_total_events: int = 8
    direction_edge_threshold: float = 0.02


@dataclass
class XauJumpPredictionResult:
    asset_coverage: pd.DataFrame
    return_panel: pd.DataFrame
    asset_return_correlations: pd.DataFrame
    asset_lead_lag_correlations: pd.DataFrame
    asset_shock_events: pd.DataFrame
    cross_asset_conditional_probabilities: pd.DataFrame
    hawkes_excitation_matrix: pd.DataFrame
    hawkes_fit_summary: pd.DataFrame
    hawkes_model: HawkesModel | None
    xau_jump_regime: pd.DataFrame
    xau_jump_predictions: pd.DataFrame


def run_xau_jump_prediction(
    config: XauJumpPredictionConfig | None = None,
) -> XauJumpPredictionResult:
    """Run the asset-only XAU jump prediction layer from TradingView CSVs."""

    config = config or XauJumpPredictionConfig()
    assets, asset_coverage = load_assets_dir(
        config.assets_dir,
        required_assets=config.required_assets,
    )
    missing = sorted(set(config.required_assets) - set(assets))
    if missing:
        return _blocked_prediction_result(
            config,
            asset_coverage,
            f"Missing required cross-asset feeds: {', '.join(missing)}.",
        )

    return_panel = build_aligned_return_panel(assets, base_asset=config.target_asset)
    if return_panel.empty:
        return _blocked_prediction_result(
            config,
            asset_coverage,
            "No aligned cross-asset return rows could be built.",
            return_panel=return_panel,
        )

    asset_return_correlations = build_asset_return_correlations(
        return_panel,
        rolling_window_bars=config.rolling_window_bars,
    )
    asset_lead_lag_correlations = build_lead_lag_correlations(
        return_panel,
        target_asset=config.target_asset,
        max_lag_minutes=config.max_lag_minutes,
    )
    asset_shock_events = build_asset_shock_events(
        return_panel,
        shock_quantile=config.asset_shock_quantile,
    )
    cross_asset_conditional_probabilities = build_conditional_shock_probabilities(
        asset_shock_events,
        return_panel,
        target_asset=config.target_asset,
        horizons_minutes=tuple(config.horizons_minutes),
    )
    observation_start = pd.Timestamp(return_panel["bar_time"].min())
    observation_end = pd.Timestamp(return_panel["bar_time"].max())
    hawkes_result = fit_directional_hawkes(
        asset_shock_events,
        observation_start,
        observation_end,
        HawkesConfig(
            half_lives_minutes=tuple(config.hawkes_half_lives_minutes),
            validation_fraction=config.hawkes_validation_fraction,
            spectral_radius_cap=config.hawkes_spectral_radius_cap,
            min_total_events=config.hawkes_min_total_events,
        ),
    )
    xau_jump_regime = build_xau_cross_asset_regime(
        return_panel,
        asset_lead_lag_correlations,
        target_asset=config.target_asset,
        rolling_window_bars=config.rolling_window_bars,
        long_window_bars=config.long_regime_window_bars,
        max_lag_minutes=config.max_lag_minutes,
        min_regime_abs_corr=config.min_regime_abs_corr,
    )
    xau_jump_predictions = build_xau_jump_predictions(
        asset_shock_events,
        cross_asset_conditional_probabilities,
        hawkes_result.model,
        xau_jump_regime,
        target_asset=config.target_asset,
        as_of_time=observation_end,
        horizons_minutes=tuple(config.horizons_minutes),
        recent_source_events=config.recent_source_events,
        direction_edge_threshold=config.direction_edge_threshold,
        return_panel_for_regime=return_panel,
        short_regime_window_bars=config.rolling_window_bars,
        long_regime_window_bars=config.long_regime_window_bars,
        max_lag_minutes=config.max_lag_minutes,
        min_regime_abs_corr=config.min_regime_abs_corr,
    )
    return XauJumpPredictionResult(
        asset_coverage=asset_coverage,
        return_panel=return_panel,
        asset_return_correlations=asset_return_correlations,
        asset_lead_lag_correlations=asset_lead_lag_correlations,
        asset_shock_events=asset_shock_events,
        cross_asset_conditional_probabilities=cross_asset_conditional_probabilities,
        hawkes_excitation_matrix=hawkes_result.excitation_matrix,
        hawkes_fit_summary=hawkes_result.fit_summary,
        hawkes_model=hawkes_result.model,
        xau_jump_regime=xau_jump_regime,
        xau_jump_predictions=xau_jump_predictions,
    )


def build_xau_cross_asset_regime(
    return_panel: pd.DataFrame,
    lead_lag_correlations: pd.DataFrame | None = None,
    target_asset: str = "xau",
    rolling_window_bars: int = 96,
    long_window_bars: int | None = None,
    max_lag_minutes: int = 120,
    min_regime_abs_corr: float = 0.30,
) -> pd.DataFrame:
    """Estimate the current cross-asset regime for XAU from recent returns."""

    as_of = (
        pd.Timestamp(return_panel["bar_time"].max())
        if return_panel is not None and not return_panel.empty and "bar_time" in return_panel
        else None
    )
    return build_xau_regime_as_of(
        return_panel,
        as_of,
        lead_lag_correlations=lead_lag_correlations,
        target_asset=target_asset,
        short_window_bars=rolling_window_bars,
        long_window_bars=long_window_bars or rolling_window_bars,
        max_lag_minutes=max_lag_minutes,
        min_regime_abs_corr=min_regime_abs_corr,
    )


def build_xau_regime_as_of(
    return_panel: pd.DataFrame,
    as_of_time: pd.Timestamp | str | None,
    lead_lag_correlations: pd.DataFrame | None = None,
    target_asset: str = "xau",
    short_window_bars: int = 96,
    long_window_bars: int = 384,
    max_lag_minutes: int = 120,
    min_regime_abs_corr: float = 0.30,
) -> pd.DataFrame:
    """Build an as-of XAU regime from cross-asset correlations only up to a signal time."""

    target_col = f"{target_asset}_return_bps"
    if return_panel is None or return_panel.empty or target_col not in return_panel:
        return _blocked_frame(
            XAU_JUMP_REGIME_COLUMNS,
            "blocked_missing_target_returns",
            f"Missing {target_col}.",
        )
    if as_of_time is None:
        return _blocked_frame(
            XAU_JUMP_REGIME_COLUMNS,
            "blocked_missing_as_of_time",
            "An as-of timestamp is required.",
        )

    as_of = pd.to_datetime(as_of_time, utc=True)
    panel = return_panel.copy()
    panel["bar_time"] = pd.to_datetime(panel["bar_time"], utc=True, errors="coerce")
    history = panel[panel["bar_time"].le(as_of)].dropna(subset=["bar_time"]).copy()
    if history.empty:
        return _blocked_frame(
            XAU_JUMP_REGIME_COLUMNS,
            "blocked_insufficient_observations",
            "No return rows are available at or before the signal time.",
        )
    step_minutes = _panel_step_minutes(history)
    lag_buffer_bars = max(0, int(math.ceil(max_lag_minutes / step_minutes)))
    lookback_bars = max(int(short_window_bars), int(long_window_bars), 3) + lag_buffer_bars + 3
    calculation_panel = history.tail(lookback_bars).copy()
    calculation_panel.attrs["step_minutes"] = step_minutes

    short_corrs = build_asset_return_correlations(
        calculation_panel,
        rolling_window_bars=max(int(short_window_bars), 3),
    )
    long_corrs = build_asset_return_correlations(
        calculation_panel,
        rolling_window_bars=max(int(long_window_bars), 3),
    )
    lead_lag = (
        build_lead_lag_correlations(
            calculation_panel,
            target_asset=target_asset,
            max_lag_minutes=max_lag_minutes,
        )
        if lead_lag_correlations is None
        else lead_lag_correlations
    )
    rows: list[dict[str, object]] = []
    for factor_col in _return_columns(return_panel):
        factor_asset = factor_col[: -len("_return_bps")]
        if factor_asset == target_asset:
            continue
        short_corr, short_obs = _pair_rolling_last_correlation(
            short_corrs,
            target_asset,
            factor_asset,
        )
        long_corr, long_obs = _pair_rolling_last_correlation(
            long_corrs,
            target_asset,
            factor_asset,
        )
        best_lag, best_lag_corr = _best_predictive_lead_lag(
            lead_lag,
            factor_asset,
        )
        influence_score = _influence_score(short_corr, best_lag_corr)
        relation = _relation_from_correlation(short_corr)
        sign_stable = _same_correlation_sign(short_corr, long_corr)
        status = (
            "ok"
            if _is_finite(short_corr) and _is_finite(long_corr)
            else "blocked_insufficient_observations"
        )
        tradeable, regime_filter_reason = _tradeable_regime_status(
            short_corr,
            long_corr,
            relation,
            min_regime_abs_corr,
        )
        rows.append(
            {
                "status": status,
                "as_of": as_of,
                "target_asset": target_asset,
                "factor_asset": factor_asset,
                "short_window_bars": int(short_window_bars),
                "long_window_bars": int(long_window_bars),
                "rolling_window_bars": int(short_window_bars),
                "observations": int(min(short_obs, long_obs)),
                "rolling_correlation": short_corr,
                "short_correlation": short_corr,
                "long_correlation": long_corr,
                "correlation_sign_stable": sign_stable,
                "best_predictive_lag_minutes": best_lag,
                "best_predictive_lag_correlation": best_lag_corr,
                "relation": relation,
                "influence_score": influence_score,
                "rank": np.nan,
                "regime_label": "",
                "regime_is_tradeable": tradeable,
                "regime_filter_reason": regime_filter_reason,
                "blocked_reason": "" if status == "ok" else "Need finite short and long rolling correlations.",
            }
        )

    if not rows:
        return _blocked_frame(
            XAU_JUMP_REGIME_COLUMNS,
            "blocked_missing_factor_returns",
            "At least one non-XAU return column is required.",
        )

    rows = sorted(
        rows,
        key=lambda row: float(row["influence_score"])
        if np.isfinite(row["influence_score"])
        else -math.inf,
        reverse=True,
    )
    top = rows[0]
    regime_label = _regime_label(top)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
        row["regime_label"] = regime_label
    return pd.DataFrame(rows, columns=XAU_JUMP_REGIME_COLUMNS)


def build_xau_jump_predictions(
    shock_events: pd.DataFrame,
    conditional_probabilities: pd.DataFrame,
    hawkes_model: HawkesModel | None,
    xau_jump_regime: pd.DataFrame | None,
    target_asset: str = "xau",
    as_of_time: pd.Timestamp | None = None,
    horizons_minutes: tuple[int, ...] = (15, 30, 60, 120),
    recent_source_events: int = 30,
    direction_edge_threshold: float = 0.02,
    return_panel_for_regime: pd.DataFrame | None = None,
    probability_thresholds: dict[int, float] | None = None,
    short_regime_window_bars: int = 96,
    long_regime_window_bars: int = 384,
    max_lag_minutes: int = 120,
    min_regime_abs_corr: float = 0.30,
) -> pd.DataFrame:
    """Predict future XAU jump risk after cross-asset shocks."""

    if shock_events is None or shock_events.empty:
        return _blocked_frame(
            XAU_JUMP_PREDICTION_COLUMNS,
            "blocked_missing_shock_events",
            "No cross-asset shock events are available.",
        )

    events = _normalise_shock_events(shock_events)
    source_events = events[events["asset"].astype(str).ne(target_asset)].sort_values("event_time")
    if recent_source_events > 0:
        source_events = source_events.tail(int(recent_source_events))
    as_of = (
        pd.Timestamp(as_of_time)
        if as_of_time is not None
        else pd.Timestamp(events["event_time"].max())
    )

    rows: list[dict[str, object]] = []
    for _, event in source_events.iterrows():
        event_time = pd.Timestamp(event["event_time"])
        event_regime = _event_regime(
            xau_jump_regime,
            return_panel_for_regime,
            event_time,
            target_asset,
            short_regime_window_bars,
            long_regime_window_bars,
            max_lag_minutes,
            min_regime_abs_corr,
        )
        regime_lookup = _regime_lookup(event_regime)
        top_regime = _top_regime_row(event_regime)
        hawkes_scores = score_hawkes_targets(
            hawkes_model,
            events,
            event_time,
            (f"{target_asset}_up", f"{target_asset}_down"),
            horizons_minutes=tuple(horizons_minutes),
            include_events_at_as_of=True,
        )
        for horizon in horizons_minutes:
            row = _prediction_row(
                prediction_type="source_event",
                prediction_time=event_time,
                source_event_time=event_time,
                source_asset=str(event["asset"]),
                source_direction=str(event["direction"]),
                source_dimension=str(event["dimension"]),
                horizon=int(horizon),
                conditional_probabilities=conditional_probabilities,
                hawkes_scores=hawkes_scores,
                hawkes_model=hawkes_model,
                regime_lookup=regime_lookup,
                top_regime=top_regime,
                target_asset=target_asset,
                direction_edge_threshold=direction_edge_threshold,
            )
            rows.append(
                _apply_prediction_gates(
                    row,
                    probability_thresholds=probability_thresholds,
                    min_regime_abs_corr=min_regime_abs_corr,
                )
            )

    latest_regime = _event_regime(
        xau_jump_regime,
        return_panel_for_regime,
        as_of,
        target_asset,
        short_regime_window_bars,
        long_regime_window_bars,
        max_lag_minutes,
        min_regime_abs_corr,
    )
    latest_regime_lookup = _regime_lookup(latest_regime)
    latest_top_regime = _top_regime_row(latest_regime)
    latest_scores = score_hawkes_targets(
        hawkes_model,
        events,
        as_of,
        (f"{target_asset}_up", f"{target_asset}_down"),
        horizons_minutes=tuple(horizons_minutes),
        include_events_at_as_of=False,
    )
    for horizon in horizons_minutes:
        row = _prediction_row(
            prediction_type="latest_state",
            prediction_time=as_of,
            source_event_time=pd.NaT,
            source_asset="",
            source_direction="",
            source_dimension="",
            horizon=int(horizon),
            conditional_probabilities=conditional_probabilities,
            hawkes_scores=latest_scores,
            hawkes_model=hawkes_model,
            regime_lookup=latest_regime_lookup,
            top_regime=latest_top_regime,
            target_asset=target_asset,
            direction_edge_threshold=direction_edge_threshold,
        )
        rows.append(
            _apply_prediction_gates(
                row,
                probability_thresholds=probability_thresholds,
                min_regime_abs_corr=min_regime_abs_corr,
            )
        )

    if not rows:
        return _blocked_frame(
            XAU_JUMP_PREDICTION_COLUMNS,
            "blocked_missing_source_events",
            "No non-XAU source shocks are available.",
        )
    return pd.DataFrame(rows, columns=XAU_JUMP_PREDICTION_COLUMNS)


def build_xau_source_event_predictions(
    source_events: pd.DataFrame,
    history_shock_events: pd.DataFrame,
    conditional_probabilities: pd.DataFrame,
    hawkes_model: HawkesModel | None,
    xau_jump_regime: pd.DataFrame | None,
    target_asset: str = "xau",
    horizons_minutes: tuple[int, ...] = (15, 30, 60, 120),
    direction_edge_threshold: float = 0.02,
    return_panel_for_regime: pd.DataFrame | None = None,
    probability_thresholds: dict[int, float] | None = None,
    short_regime_window_bars: int = 96,
    long_regime_window_bars: int = 384,
    max_lag_minutes: int = 120,
    min_regime_abs_corr: float = 0.30,
) -> pd.DataFrame:
    """Predict future XAU jump risk for known source events.

    ``history_shock_events`` should contain only shocks known at each source
    timestamp. Same-timestamp non-XAU source shocks are included in the Hawkes
    state, but same-timestamp XAU shocks are excluded to avoid look-ahead.
    """

    if source_events is None or source_events.empty:
        return pd.DataFrame(columns=XAU_JUMP_PREDICTION_COLUMNS)

    sources = _normalise_shock_events(source_events)
    sources = sources[sources["asset"].astype(str).ne(target_asset)].sort_values("event_time")
    history = (
        _normalise_shock_events(history_shock_events)
        if history_shock_events is not None and not history_shock_events.empty
        else pd.DataFrame(columns=sources.columns)
    )
    all_events = (
        pd.concat([history, sources], ignore_index=True)
        .drop_duplicates(subset=["event_time", "dimension"])
        .reset_index(drop=True)
    )

    rows: list[dict[str, object]] = []
    for _, event in sources.iterrows():
        event_time = pd.Timestamp(event["event_time"])
        event_regime = _event_regime(
            xau_jump_regime,
            return_panel_for_regime,
            event_time,
            target_asset,
            short_regime_window_bars,
            long_regime_window_bars,
            max_lag_minutes,
            min_regime_abs_corr,
        )
        regime_lookup = _regime_lookup(event_regime)
        top_regime = _top_regime_row(event_regime)
        known_events = all_events[
            (pd.to_datetime(all_events["event_time"], utc=True) < event_time)
            | (
                pd.to_datetime(all_events["event_time"], utc=True).eq(event_time)
                & all_events["asset"].astype(str).ne(target_asset)
            )
        ].copy()
        hawkes_scores = score_hawkes_targets(
            hawkes_model,
            known_events,
            event_time,
            (f"{target_asset}_up", f"{target_asset}_down"),
            horizons_minutes=tuple(horizons_minutes),
            include_events_at_as_of=True,
        )
        for horizon in horizons_minutes:
            row = _prediction_row(
                prediction_type="source_event",
                prediction_time=event_time,
                source_event_time=event_time,
                source_asset=str(event["asset"]),
                source_direction=str(event["direction"]),
                source_dimension=str(event["dimension"]),
                horizon=int(horizon),
                conditional_probabilities=conditional_probabilities,
                hawkes_scores=hawkes_scores,
                hawkes_model=hawkes_model,
                regime_lookup=regime_lookup,
                top_regime=top_regime,
                target_asset=target_asset,
                direction_edge_threshold=direction_edge_threshold,
            )
            rows.append(
                _apply_prediction_gates(
                    row,
                    probability_thresholds=probability_thresholds,
                    min_regime_abs_corr=min_regime_abs_corr,
                )
            )
    return pd.DataFrame(rows, columns=XAU_JUMP_PREDICTION_COLUMNS)


def write_xau_jump_prediction_outputs(
    out_dir: str | Path,
    result: XauJumpPredictionResult,
) -> dict[str, Path]:
    """Write standalone prediction CSVs and a compact Markdown summary."""

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    outputs = {
        "asset_coverage": out_path / "asset_coverage.csv",
        "asset_return_correlations": out_path / "asset_return_correlations.csv",
        "asset_lead_lag_correlations": out_path / "asset_lead_lag_correlations.csv",
        "asset_shock_events": out_path / "asset_shock_events.csv",
        "cross_asset_conditional_probabilities": out_path
        / "cross_asset_conditional_probabilities.csv",
        "hawkes_excitation_matrix": out_path / "hawkes_excitation_matrix.csv",
        "hawkes_fit_summary": out_path / "hawkes_fit_summary.csv",
        "xau_jump_regime": out_path / "xau_jump_regime.csv",
        "xau_jump_predictions": out_path / "xau_jump_predictions.csv",
        "summary": out_path / "xau_jump_prediction_summary.md",
    }
    result.asset_coverage.to_csv(outputs["asset_coverage"], index=False)
    result.asset_return_correlations.to_csv(outputs["asset_return_correlations"], index=False)
    result.asset_lead_lag_correlations.to_csv(outputs["asset_lead_lag_correlations"], index=False)
    result.asset_shock_events.to_csv(outputs["asset_shock_events"], index=False)
    result.cross_asset_conditional_probabilities.to_csv(
        outputs["cross_asset_conditional_probabilities"],
        index=False,
    )
    result.hawkes_excitation_matrix.to_csv(outputs["hawkes_excitation_matrix"], index=False)
    result.hawkes_fit_summary.to_csv(outputs["hawkes_fit_summary"], index=False)
    result.xau_jump_regime.to_csv(outputs["xau_jump_regime"], index=False)
    result.xau_jump_predictions.to_csv(outputs["xau_jump_predictions"], index=False)
    outputs["summary"].write_text(build_xau_jump_prediction_summary(result), encoding="utf-8")
    return outputs


def build_xau_jump_prediction_summary(result: XauJumpPredictionResult) -> str:
    """Build a concise Markdown summary for the standalone prediction command."""

    lines = [
        "# XAU Jump Prediction",
        "",
        "This report uses cross-asset 15-minute OHLC shocks, conditional shock probabilities, and a directional Hawkes process. It is a probabilistic signal, not causal proof.",
        "",
        "## Asset Coverage",
        "",
    ]
    lines.extend(
        _markdown_table(
            result.asset_coverage[
                _available_columns(
                    result.asset_coverage,
                    [
                        "asset",
                        "status",
                        "loaded_rows",
                        "start_time",
                        "end_time",
                        "median_step_minutes",
                        "blocked_reason",
                    ],
                )
            ].head(12)
        )
    )
    lines.extend(["", "## Current XAU Cross-Asset Regime", ""])
    lines.extend(
        _markdown_table(
            result.xau_jump_regime[
                _available_columns(
                    result.xau_jump_regime,
                    [
                        "factor_asset",
                        "relation",
                        "rolling_correlation",
                        "best_predictive_lag_minutes",
                        "best_predictive_lag_correlation",
                        "influence_score",
                        "rank",
                        "regime_label",
                        "status",
                    ],
                )
            ].head(8)
        )
    )
    lines.extend(["", "## Hawkes Validation", ""])
    lines.extend(
        _markdown_table(
            result.hawkes_fit_summary[
                _available_columns(
                    result.hawkes_fit_summary,
                    [
                        "model",
                        "half_life_minutes",
                        "validation_improvement_vs_poisson",
                        "validation_improvement_vs_self",
                        "selected",
                        "validation_supported",
                        "status",
                        "blocked_reason",
                    ],
                )
            ].head(12)
        )
    )
    lines.extend(["", "## XAU Jump Predictions", ""])
    predictions = result.xau_jump_predictions.copy()
    if "prediction_type" in predictions:
        predictions = predictions.sort_values(
            ["prediction_type", "prediction_time", "horizon_minutes"],
            ascending=[True, False, True],
        )
    lines.extend(
        _markdown_table(
            predictions[
                _available_columns(
                    predictions,
                    [
                        "prediction_type",
                        "prediction_time",
                        "source_dimension",
                        "horizon_minutes",
                        "xau_jump_probability",
                        "xau_up_probability",
                        "xau_down_probability",
                        "predicted_direction",
                        "is_actionable",
                        "filter_reason",
                        "top_hawkes_driver",
                        "regime_label",
                        "status",
                    ],
                )
            ].head(20)
        )
    )
    lines.extend(
        [
            "",
            "## Caveats",
            "",
            "- Direction should be read conditionally on the current cross-asset regime; unconditional correlation can flip across regimes.",
            "- Same-bar cross-asset shocks are treated as post-event state for source-event predictions, not as proof that the source caused XAU.",
            "- A Hawkes model is used in blended probabilities only when it beats Poisson and self-only validation baselines.",
            "",
        ]
    )
    return "\n".join(lines)


def _prediction_row(
    prediction_type: str,
    prediction_time: pd.Timestamp,
    source_event_time: pd.Timestamp | pd.NaT,
    source_asset: str,
    source_direction: str,
    source_dimension: str,
    horizon: int,
    conditional_probabilities: pd.DataFrame,
    hawkes_scores: pd.DataFrame,
    hawkes_model: HawkesModel | None,
    regime_lookup: dict[str, pd.Series],
    top_regime: pd.Series | None,
    target_asset: str,
    direction_edge_threshold: float,
) -> dict[str, object]:
    target_any = f"{target_asset}_any"
    target_up = f"{target_asset}_up"
    target_down = f"{target_asset}_down"
    conditional_any, base_any, uplift_any = _conditional_values(
        conditional_probabilities,
        source_dimension,
        target_any,
        horizon,
    )
    conditional_up, _, _ = _conditional_values(
        conditional_probabilities,
        source_dimension,
        target_up,
        horizon,
    )
    conditional_down, _, _ = _conditional_values(
        conditional_probabilities,
        source_dimension,
        target_down,
        horizon,
    )

    hawkes_up, top_up = _hawkes_value(hawkes_scores, target_up, horizon)
    hawkes_down, top_down = _hawkes_value(hawkes_scores, target_down, horizon)
    hawkes_any = _probability_any(hawkes_up, hawkes_down)
    use_hawkes = bool(hawkes_model is not None and hawkes_model.validation_supported)
    up_probability = _blend_probability(conditional_up, hawkes_up if use_hawkes else np.nan)
    down_probability = _blend_probability(conditional_down, hawkes_down if use_hawkes else np.nan)
    jump_probability = _blend_probability(conditional_any, hawkes_any if use_hawkes else np.nan)
    predicted_direction, direction_edge = _direction_from_probabilities(
        up_probability,
        down_probability,
        direction_edge_threshold,
    )

    source_regime = regime_lookup.get(source_asset)
    if (
        predicted_direction == "unclear"
        and not _is_finite(direction_edge)
        and source_regime is not None
    ):
        fallback_direction = _regime_implied_direction(source_direction, source_regime)
        if fallback_direction != "unclear":
            predicted_direction = fallback_direction

    status, blocked_reason = _prediction_status(
        jump_probability,
        predicted_direction,
        hawkes_model,
        use_hawkes,
    )
    top_driver = top_up if _finite_or_nan(hawkes_up) >= _finite_or_nan(hawkes_down) else top_down
    return {
        "status": status,
        "prediction_type": prediction_type,
        "prediction_time": prediction_time,
        "source_event_time": source_event_time,
        "source_asset": source_asset,
        "source_direction": source_direction,
        "source_dimension": source_dimension,
        "horizon_minutes": int(horizon),
        "xau_jump_probability": jump_probability,
        "xau_up_probability": up_probability,
        "xau_down_probability": down_probability,
        "predicted_direction": predicted_direction,
        "is_actionable": False,
        "actionable_direction": "",
        "probability_threshold": np.nan,
        "probability_gate_passed": False,
        "regime_gate_passed": False,
        "filter_reason": "not_evaluated",
        "direction_edge": direction_edge,
        "base_jump_probability": base_any,
        "conditional_jump_probability": conditional_any,
        "conditional_up_probability": conditional_up,
        "conditional_down_probability": conditional_down,
        "conditional_uplift_ratio": uplift_any,
        "hawkes_jump_probability": hawkes_any,
        "hawkes_up_probability": hawkes_up,
        "hawkes_down_probability": hawkes_down,
        "top_hawkes_driver": top_driver,
        "hawkes_validation_supported": bool(
            hawkes_model is not None and hawkes_model.validation_supported
        ),
        "regime_label": _series_get(top_regime, "regime_label", ""),
        "regime_top_asset": _series_get(top_regime, "factor_asset", ""),
        "regime_top_relation": _series_get(top_regime, "relation", ""),
        "regime_top_correlation": _series_get(top_regime, "rolling_correlation", np.nan),
        "regime_top_long_correlation": _series_get(top_regime, "long_correlation", np.nan),
        "regime_top_sign_stable": _series_get(top_regime, "correlation_sign_stable", False),
        "regime_is_tradeable": _series_get(top_regime, "regime_is_tradeable", False),
        "regime_filter_reason": _series_get(top_regime, "regime_filter_reason", "unknown_regime"),
        "source_regime_relation": _series_get(source_regime, "relation", ""),
        "source_regime_correlation": _series_get(source_regime, "rolling_correlation", np.nan),
        "source_regime_long_correlation": _series_get(source_regime, "long_correlation", np.nan),
        "source_regime_sign_stable": _series_get(source_regime, "correlation_sign_stable", False),
        "source_regime_influence_score": _series_get(source_regime, "influence_score", np.nan),
        "blocked_reason": blocked_reason,
    }


def _blocked_prediction_result(
    config: XauJumpPredictionConfig,
    asset_coverage: pd.DataFrame,
    reason: str,
    return_panel: pd.DataFrame | None = None,
) -> XauJumpPredictionResult:
    return XauJumpPredictionResult(
        asset_coverage=asset_coverage,
        return_panel=pd.DataFrame(columns=["bar_time"]) if return_panel is None else return_panel,
        asset_return_correlations=blocked_cross_asset_frame(CORRELATION_COLUMNS, reason),
        asset_lead_lag_correlations=blocked_cross_asset_frame(LEAD_LAG_COLUMNS, reason),
        asset_shock_events=blocked_cross_asset_frame(SHOCK_EVENT_COLUMNS, reason),
        cross_asset_conditional_probabilities=blocked_cross_asset_frame(
            CONDITIONAL_COLUMNS,
            reason,
        ),
        hawkes_excitation_matrix=blocked_cross_asset_frame(HAWKES_EXCITATION_COLUMNS, reason),
        hawkes_fit_summary=blocked_cross_asset_frame(HAWKES_FIT_COLUMNS, reason),
        hawkes_model=None,
        xau_jump_regime=_blocked_frame(
            XAU_JUMP_REGIME_COLUMNS,
            "blocked_missing_cross_asset_inputs",
            reason,
        ),
        xau_jump_predictions=_blocked_frame(
            XAU_JUMP_PREDICTION_COLUMNS,
            "blocked_missing_cross_asset_inputs",
            reason,
        ),
    )


def _normalise_shock_events(shock_events: pd.DataFrame) -> pd.DataFrame:
    out = shock_events.copy()
    out["event_time"] = pd.to_datetime(out["event_time"], utc=True, errors="coerce")
    if "dimension" not in out:
        out["dimension"] = ""
    if "asset" not in out:
        out["asset"] = out["dimension"].astype(str).str.split("_").str[0]
    if "direction" not in out:
        out["direction"] = out["dimension"].astype(str).str.split("_").str[-1]
    return out.dropna(subset=["event_time"]).reset_index(drop=True)


def _return_columns(frame: pd.DataFrame) -> list[str]:
    return [col for col in frame.columns if col.endswith("_return_bps")]


def _panel_step_minutes(frame: pd.DataFrame) -> float:
    attr_value = frame.attrs.get("step_minutes")
    if _is_finite(attr_value) and float(attr_value) > 0:
        return float(attr_value)
    if "bar_time" not in frame or len(frame) < 2:
        return 15.0
    times = pd.to_datetime(frame["bar_time"], utc=True, errors="coerce").dropna().sort_values()
    diffs = times.diff().dropna().dt.total_seconds() / 60.0
    diffs = diffs[diffs > 0]
    if diffs.empty:
        return 15.0
    return float(diffs.median())


def _event_regime(
    fallback_regime: pd.DataFrame | None,
    return_panel_for_regime: pd.DataFrame | None,
    as_of_time: pd.Timestamp,
    target_asset: str,
    short_window_bars: int,
    long_window_bars: int,
    max_lag_minutes: int,
    min_regime_abs_corr: float,
) -> pd.DataFrame | None:
    if return_panel_for_regime is None or return_panel_for_regime.empty:
        return fallback_regime
    return build_xau_regime_as_of(
        return_panel_for_regime,
        as_of_time,
        target_asset=target_asset,
        short_window_bars=short_window_bars,
        long_window_bars=long_window_bars,
        max_lag_minutes=max_lag_minutes,
        min_regime_abs_corr=min_regime_abs_corr,
    )


def _pair_rolling_last_correlation(
    correlations: pd.DataFrame,
    target_asset: str,
    factor_asset: str,
) -> tuple[float, int]:
    required = {
        "asset_x",
        "asset_y",
        "method",
        "rolling_last_correlation",
        "observations",
    }
    if correlations is None or correlations.empty or not required.issubset(correlations.columns):
        return np.nan, 0
    left = correlations["asset_x"].astype(str)
    right = correlations["asset_y"].astype(str)
    pair = correlations[
        (
            left.eq(target_asset)
            & right.eq(factor_asset)
            | left.eq(factor_asset)
            & right.eq(target_asset)
        )
        & correlations["method"].astype(str).eq("pearson")
    ].copy()
    if pair.empty:
        return np.nan, 0
    row = pair.iloc[0]
    return _to_float(row.get("rolling_last_correlation", np.nan)), int(
        _to_float(row.get("observations", 0)) if _is_finite(row.get("observations", 0)) else 0
    )


def _same_correlation_sign(short_corr: object, long_corr: object) -> bool:
    if not (_is_finite(short_corr) and _is_finite(long_corr)):
        return False
    short_sign = int(np.sign(float(short_corr)))
    long_sign = int(np.sign(float(long_corr)))
    return short_sign != 0 and short_sign == long_sign


def _tradeable_regime_status(
    short_corr: object,
    long_corr: object,
    relation: str,
    min_regime_abs_corr: float,
) -> tuple[bool, str]:
    if relation in {"", "unknown"} or not (_is_finite(short_corr) and _is_finite(long_corr)):
        return False, "unknown_regime"
    if not _same_correlation_sign(short_corr, long_corr):
        return False, "market_break_sign_flip"
    if relation == "mixed" or abs(float(short_corr)) < float(min_regime_abs_corr):
        return False, "weak_correlation"
    return True, ""


def _apply_prediction_gates(
    row: dict[str, object],
    probability_thresholds: dict[int, float] | None,
    min_regime_abs_corr: float,
) -> dict[str, object]:
    probability_threshold, probability_passed, probability_reason = _probability_gate_status(
        row,
        probability_thresholds,
    )
    regime_passed, regime_reason = _regime_gate_status(row, min_regime_abs_corr)
    direction = str(row.get("predicted_direction", "") or "")
    direction_passed = direction in {"up", "down"}
    status = str(row.get("status", "") or "")
    status_passed = not status.startswith("blocked")

    filter_reason = ""
    if not status_passed:
        filter_reason = str(row.get("blocked_reason", "") or status)
    elif not regime_passed:
        filter_reason = regime_reason
    elif not probability_passed:
        filter_reason = probability_reason
    elif not direction_passed:
        filter_reason = "unclear_direction"

    is_actionable = bool(status_passed and regime_passed and probability_passed and direction_passed)
    row["is_actionable"] = is_actionable
    row["actionable_direction"] = direction if is_actionable else ""
    row["probability_threshold"] = probability_threshold
    row["probability_gate_passed"] = bool(probability_passed)
    row["regime_gate_passed"] = bool(regime_passed)
    row["filter_reason"] = filter_reason
    return row


def _probability_gate_status(
    row: dict[str, object],
    probability_thresholds: dict[int, float] | None,
) -> tuple[float, bool, str]:
    if probability_thresholds is None:
        return np.nan, True, ""
    horizon = int(row.get("horizon_minutes", 0) or 0)
    threshold = probability_thresholds.get(horizon, np.nan)
    if not _is_finite(threshold):
        return np.nan, False, "missing_probability_threshold"
    probability = row.get("xau_jump_probability", np.nan)
    if not _is_finite(probability):
        return float(threshold), False, "missing_probability"
    passed = float(probability) >= float(threshold)
    return float(threshold), passed, "" if passed else "low_probability"


def _regime_gate_status(
    row: dict[str, object],
    min_regime_abs_corr: float,
) -> tuple[bool, str]:
    source_asset = str(row.get("source_asset", "") or "")
    top_asset = str(row.get("regime_top_asset", "") or "")
    if not source_asset or not top_asset:
        return False, "unknown_regime"
    if source_asset != top_asset:
        return False, "wrong_regime_asset"
    relation = str(row.get("regime_top_relation", "") or "")
    short_corr = row.get("regime_top_correlation", np.nan)
    long_corr = row.get("regime_top_long_correlation", np.nan)
    tradeable, reason = _tradeable_regime_status(
        short_corr,
        long_corr,
        relation,
        min_regime_abs_corr,
    )
    return tradeable, reason


def _best_predictive_lead_lag(
    lead_lag_correlations: pd.DataFrame | None,
    factor_asset: str,
) -> tuple[float, float]:
    if lead_lag_correlations is None or lead_lag_correlations.empty:
        return np.nan, np.nan
    if "factor_asset" not in lead_lag_correlations:
        return np.nan, np.nan
    subset = lead_lag_correlations[
        lead_lag_correlations["factor_asset"].astype(str).eq(factor_asset)
    ].copy()
    if subset.empty or "correlation" not in subset:
        return np.nan, np.nan
    subset = subset[
        subset["status"].astype(str).eq("ok")
        & subset["lag_minutes"].astype(float).ge(0)
    ].replace([np.inf, -np.inf], np.nan)
    subset = subset.dropna(subset=["correlation"])
    if subset.empty:
        return np.nan, np.nan
    row = subset.loc[subset["correlation"].abs().idxmax()]
    return float(row["lag_minutes"]), float(row["correlation"])


def _influence_score(rolling_corr: object, lead_lag_corr: object) -> float:
    values = [abs(float(value)) for value in [rolling_corr, lead_lag_corr] if _is_finite(value)]
    return max(values) if values else np.nan


def _relation_from_correlation(correlation: object) -> str:
    if not _is_finite(correlation):
        return "unknown"
    value = float(correlation)
    if abs(value) < 0.15:
        return "mixed"
    return "direct" if value > 0 else "inverse"


def _regime_label(row: dict[str, object]) -> str:
    factor = str(row.get("factor_asset", "") or "")
    relation = str(row.get("relation", "") or "")
    if not factor or relation in {"", "unknown"}:
        return "xau_cross_asset_regime_unknown"
    return f"xau_{relation}_to_{factor}"


def _regime_lookup(xau_jump_regime: pd.DataFrame | None) -> dict[str, pd.Series]:
    if xau_jump_regime is None or xau_jump_regime.empty or "factor_asset" not in xau_jump_regime:
        return {}
    ok = xau_jump_regime[xau_jump_regime["status"].astype(str).eq("ok")]
    return {
        str(row["factor_asset"]): row
        for _, row in ok.iterrows()
    }


def _top_regime_row(xau_jump_regime: pd.DataFrame | None) -> pd.Series | None:
    if xau_jump_regime is None or xau_jump_regime.empty or "rank" not in xau_jump_regime:
        return None
    ok = xau_jump_regime[xau_jump_regime["status"].astype(str).eq("ok")]
    if ok.empty:
        return None
    ranked = ok.sort_values("rank", na_position="last")
    return ranked.iloc[0]


def _conditional_values(
    conditional_probabilities: pd.DataFrame,
    source_dimension: str,
    target_dimension: str,
    horizon: int,
) -> tuple[float, float, float]:
    if (
        conditional_probabilities is None
        or conditional_probabilities.empty
        or not source_dimension
    ):
        return np.nan, np.nan, np.nan
    required = {"source_dimension", "target_dimension", "horizon_minutes"}
    if not required.issubset(conditional_probabilities.columns):
        return np.nan, np.nan, np.nan
    horizon_values = pd.to_numeric(
        conditional_probabilities["horizon_minutes"],
        errors="coerce",
    )
    match = conditional_probabilities[
        conditional_probabilities["source_dimension"].astype(str).eq(source_dimension)
        & conditional_probabilities["target_dimension"].astype(str).eq(target_dimension)
        & horizon_values.eq(int(horizon))
    ]
    if match.empty:
        return np.nan, np.nan, np.nan
    row = match.iloc[0]
    return (
        _to_float(row.get("conditional_probability", np.nan)),
        _to_float(row.get("base_probability", np.nan)),
        _to_float(row.get("uplift_ratio", np.nan)),
    )


def _hawkes_value(
    hawkes_scores: pd.DataFrame,
    target_dimension: str,
    horizon: int,
) -> tuple[float, str]:
    if hawkes_scores is None or hawkes_scores.empty:
        return np.nan, ""
    horizon_values = pd.to_numeric(hawkes_scores["horizon_minutes"], errors="coerce")
    match = hawkes_scores[
        hawkes_scores["target_dimension"].astype(str).eq(target_dimension)
        & horizon_values.eq(int(horizon))
    ]
    if match.empty:
        return np.nan, ""
    row = match.iloc[0]
    return _to_float(row.get("hawkes_probability", np.nan)), str(row.get("top_hawkes_driver", "") or "")


def _probability_any(up_probability: object, down_probability: object) -> float:
    if not (_is_finite(up_probability) and _is_finite(down_probability)):
        return np.nan
    up = min(max(float(up_probability), 0.0), 1.0)
    down = min(max(float(down_probability), 0.0), 1.0)
    return 1.0 - (1.0 - up) * (1.0 - down)


def _blend_probability(*values: object) -> float:
    finite = [min(max(float(value), 0.0), 1.0) for value in values if _is_finite(value)]
    if not finite:
        return np.nan
    return float(np.mean(finite))


def _direction_from_probabilities(
    up_probability: object,
    down_probability: object,
    threshold: float,
) -> tuple[str, float]:
    if not (_is_finite(up_probability) and _is_finite(down_probability)):
        return "unclear", np.nan
    edge = float(up_probability) - float(down_probability)
    if abs(edge) < threshold:
        return "unclear", edge
    return ("up" if edge > 0 else "down"), edge


def _regime_implied_direction(source_direction: str, source_regime: pd.Series) -> str:
    relation = str(source_regime.get("relation", "") or "")
    influence_score = _to_float(source_regime.get("influence_score", np.nan))
    if not _is_finite(influence_score) or influence_score < 0.15:
        return "unclear"
    if source_direction not in {"up", "down"}:
        return "unclear"
    if relation == "direct":
        return source_direction
    if relation == "inverse":
        return "down" if source_direction == "up" else "up"
    return "unclear"


def _prediction_status(
    jump_probability: object,
    predicted_direction: str,
    hawkes_model: HawkesModel | None,
    use_hawkes: bool,
) -> tuple[str, str]:
    reason = ""
    if hawkes_model is None:
        reason = "No fitted Hawkes model is available; prediction uses conditional/regime signals only."
    elif not use_hawkes:
        reason = hawkes_model.blocked_reason
    if _is_finite(jump_probability):
        return ("ok" if use_hawkes else "ok_without_validated_hawkes"), reason
    if predicted_direction != "unclear":
        return "ok_regime_direction_only", reason
    return "blocked_insufficient_prediction_signal", reason or "No finite probability or regime direction signal."


def _series_get(row: pd.Series | None, key: str, default: object) -> object:
    if row is None:
        return default
    return row.get(key, default)


def _finite_or_nan(value: object) -> float:
    return float(value) if _is_finite(value) else -math.inf


def _to_float(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if math.isfinite(number) else np.nan


def _is_finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _blocked_frame(columns: list[str], status: str, reason: str) -> pd.DataFrame:
    row = {col: "" for col in columns}
    if "status" in row:
        row["status"] = status
    if "blocked_reason" in row:
        row["blocked_reason"] = reason
    return pd.DataFrame([row], columns=columns)


def _available_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    return [col for col in columns if col in frame.columns]


def _markdown_table(df: pd.DataFrame) -> list[str]:
    if df.empty:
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
