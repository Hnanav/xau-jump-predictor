"""Precision-first tuning utilities for the standalone XAU predictor."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .forward_test import ForwardTestConfig, ForwardTestResult, run_forward_test


DEFAULT_TUNING_GRID = {
    "asset_shock_quantile": (0.985, 0.99, 0.995),
    "probability_gate_quantile": (0.90, 0.95, 0.975),
    "direction_edge_threshold": (0.02, 0.04, 0.06, 0.08),
    "rolling_window_bars": (64, 96, 128),
    "long_regime_window_bars": (256, 384, 512),
    "min_regime_abs_corr": (0.30, 0.40, 0.50),
    "max_lag_minutes": (30, 60, 90, 120),
    "hawkes_half_lives_minutes": ((15,), (30,), (15, 30)),
    "hawkes_validation_fraction": (0.30, 0.40),
    "hawkes_min_total_events": (8, 16, 24),
}

FULL_GRID_ORDER = (
    "asset_shock_quantile",
    "probability_gate_quantile",
    "direction_edge_threshold",
    "rolling_window_bars",
    "long_regime_window_bars",
    "min_regime_abs_corr",
    "max_lag_minutes",
    "hawkes_half_lives_minutes",
    "hawkes_validation_fraction",
    "hawkes_min_total_events",
)
SENSITIVITY_FIELDS = (
    "direction_edge_threshold",
    "probability_gate_quantile",
    "max_lag_minutes",
)


@dataclass(frozen=True)
class PrecisionTuningConfig:
    assets_dir: str | Path = "data/assets"
    out_dir: str | Path = "reports/xau_tuning_precision"
    target_horizon: int = 15
    min_actionable_predictions: int = 20
    batch_count: int = 1
    batch_index: int = 0
    max_configs: int = 0
    grid_mode: str = "full"
    base_config_path: str | Path | None = None
    include_baseline: bool = True


@dataclass(frozen=True)
class PrecisionTuningArtifacts:
    tuning_results: Path
    tuning_summary: Path
    best_config: Path
    gate_audit_filter: Path
    gate_audit_funnel: Path
    gate_audit_precision: Path
    sensitivity_results: Path


@dataclass(frozen=True)
class PrecisionTuningResult:
    baseline_row: dict[str, Any]
    best_row: dict[str, Any]
    tuning_results: pd.DataFrame
    sensitivity_results: pd.DataFrame
    gate_audit_filter: pd.DataFrame
    gate_audit_funnel: pd.DataFrame
    gate_audit_precision: pd.DataFrame
    retained_baseline: bool


def run_precision_tuning(config: PrecisionTuningConfig | None = None) -> PrecisionTuningResult:
    """Evaluate a deterministic config grid and select a precision-first winner."""

    config = config or PrecisionTuningConfig()
    base_config = ForwardTestConfig(assets_dir=config.assets_dir, horizons_minutes=(config.target_horizon,))
    candidates = list(_candidate_configs(base_config, config))
    if not candidates:
        raise ValueError("No tuning candidates were generated for the requested batch/grid mode.")

    rows: list[dict[str, Any]] = []
    run_cache: dict[str, ForwardTestResult] = {}
    for candidate_id, candidate in candidates:
        result = run_forward_test(candidate)
        run_cache[candidate_id] = result
        rows.append(
            _tuning_row(
                candidate_id,
                candidate,
                result,
                target_horizon=config.target_horizon,
                min_actionable_predictions=config.min_actionable_predictions,
            )
        )

    tuning_results = pd.DataFrame(rows)
    if tuning_results.empty:
        raise ValueError("Tuning run completed without any rows.")
    tuning_results = _sort_tuning_rows(tuning_results)

    baseline_row = _baseline_row(tuning_results)
    best_row = _best_row(tuning_results)
    retained_baseline = False
    if baseline_row is not None and best_row is not None:
        baseline_better = _selection_key(baseline_row) <= _selection_key(best_row)
        if baseline_better:
            best_row = dict(baseline_row)
            retained_baseline = True

    if best_row is None:
        raise ValueError("No baseline or eligible tuning row was available for selection.")

    best_result = run_cache[str(best_row["candidate_id"])]
    gate_filter = build_gate_audit_filter(best_result.forward_predictions)
    gate_funnel = build_gate_audit_funnel(best_result.forward_predictions)
    gate_precision = build_precision_by_source(best_result.forward_predictions, config.target_horizon)
    sensitivity = evaluate_sensitivity(
        ForwardTestConfig(**_row_to_forward_kwargs(best_row, assets_dir=config.assets_dir)),
        target_horizon=config.target_horizon,
        min_actionable_predictions=config.min_actionable_predictions,
    )
    if _plateau_failed(sensitivity, best_row, baseline_row):
        if baseline_row is not None:
            best_row = dict(baseline_row)
            best_result = run_cache[str(best_row["candidate_id"])]
            gate_filter = build_gate_audit_filter(best_result.forward_predictions)
            gate_funnel = build_gate_audit_funnel(best_result.forward_predictions)
            gate_precision = build_precision_by_source(best_result.forward_predictions, config.target_horizon)
            retained_baseline = True

    return PrecisionTuningResult(
        baseline_row=dict(baseline_row) if baseline_row is not None else {},
        best_row=dict(best_row),
        tuning_results=tuning_results,
        sensitivity_results=sensitivity,
        gate_audit_filter=gate_filter,
        gate_audit_funnel=gate_funnel,
        gate_audit_precision=gate_precision,
        retained_baseline=retained_baseline,
    )


def write_precision_tuning_outputs(
    config: PrecisionTuningConfig,
    result: PrecisionTuningResult,
) -> PrecisionTuningArtifacts:
    """Write tuning results and audit artifacts to disk."""

    out_dir = Path(config.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifacts = PrecisionTuningArtifacts(
        tuning_results=out_dir / "tuning_results.csv",
        tuning_summary=out_dir / "tuning_summary.md",
        best_config=out_dir / "best_config.json",
        gate_audit_filter=out_dir / "best_gate_audit_filter.csv",
        gate_audit_funnel=out_dir / "best_gate_audit_funnel.csv",
        gate_audit_precision=out_dir / "best_precision_by_source_dimension.csv",
        sensitivity_results=out_dir / "sensitivity_results.csv",
    )
    result.tuning_results.to_csv(artifacts.tuning_results, index=False)
    result.gate_audit_filter.to_csv(artifacts.gate_audit_filter, index=False)
    result.gate_audit_funnel.to_csv(artifacts.gate_audit_funnel, index=False)
    result.gate_audit_precision.to_csv(artifacts.gate_audit_precision, index=False)
    result.sensitivity_results.to_csv(artifacts.sensitivity_results, index=False)
    artifacts.best_config.write_text(
        json.dumps(
            {
                "selected_from_candidate_id": result.best_row["candidate_id"],
                "retained_baseline": result.retained_baseline,
                "selection_rationale": _selection_note(result.best_row, result.baseline_row),
                "forward_test_config": _row_to_jsonable_forward_kwargs(result.best_row),
                "target_horizon": config.target_horizon,
                "min_actionable_predictions": config.min_actionable_predictions,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    artifacts.tuning_summary.write_text(
        build_precision_tuning_summary(config, result),
        encoding="utf-8",
    )
    return artifacts


def build_precision_tuning_summary(
    config: PrecisionTuningConfig,
    result: PrecisionTuningResult,
) -> str:
    """Build a concise Markdown summary for the tuning run."""

    best = result.best_row
    baseline = result.baseline_row
    lines = [
        "# XAU Precision Tuning",
        "",
        f"Target horizon: `{config.target_horizon}` minutes",
        f"Minimum actionable predictions: `{config.min_actionable_predictions}`",
        "",
        "## Selection",
        "",
    ]
    if baseline:
        lines.append(
            f"- Baseline precision: `{_fmt_float(baseline.get('precision'))}` "
            f"with `{int(baseline.get('actionable_predictions', 0))}` actionable predictions."
        )
    lines.append(
        f"- Selected candidate: `{best.get('candidate_id', '')}` "
        f"with precision `{_fmt_float(best.get('precision'))}`, "
        f"false positives `{int(best.get('false_positives', 0))}`, "
        f"true positives `{int(best.get('true_positives', 0))}`, "
        f"actionable predictions `{int(best.get('actionable_predictions', 0))}`."
    )
    lines.append(f"- Selection note: {_selection_note(best, baseline)}")
    lines.extend(["", "## Top Candidates", ""])
    lines.extend(_markdown_table(result.tuning_results.head(15)))
    lines.extend(["", "## Sensitivity", ""])
    lines.extend(_markdown_table(result.sensitivity_results))
    lines.extend(["", "## Gate Audit By Filter", ""])
    lines.extend(_markdown_table(result.gate_audit_filter.head(20)))
    lines.extend(["", "## Funnel Audit", ""])
    lines.extend(_markdown_table(result.gate_audit_funnel))
    lines.extend(["", "## Precision By Source Dimension", ""])
    lines.extend(_markdown_table(result.gate_audit_precision))
    return "\n".join(lines) + "\n"


def build_gate_audit_filter(predictions: pd.DataFrame) -> pd.DataFrame:
    """Break down filter reasons by horizon/source/regime for diagnostics."""

    frame = _prepare_predictions(predictions)
    if frame.empty:
        return pd.DataFrame(
            columns=["horizon_minutes", "source_dimension", "regime_label", "filter_reason", "rows"]
        )
    grouped = (
        frame.groupby(
            ["horizon_minutes", "source_dimension", "regime_label", "filter_reason"],
            dropna=False,
        )
        .size()
        .reset_index(name="rows")
        .sort_values(["horizon_minutes", "rows", "source_dimension"], ascending=[True, False, True])
        .reset_index(drop=True)
    )
    return grouped


def build_gate_audit_funnel(predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize pass rates from raw source shock to actionable prediction."""

    frame = _prepare_predictions(predictions)
    if frame.empty:
        return pd.DataFrame(
            columns=[
                "horizon_minutes",
                "raw_rows",
                "probability_gate_pass_rows",
                "regime_gate_pass_rows",
                "actionable_rows",
                "probability_gate_pass_rate",
                "regime_gate_pass_rate",
                "actionable_rate",
            ]
        )
    rows = []
    for horizon, group in frame.groupby("horizon_minutes", dropna=False):
        raw_rows = int(len(group))
        probability_rows = int(group["probability_gate_passed"].sum())
        regime_rows = int(group["regime_gate_passed"].sum())
        actionable_rows = int(group["is_actionable"].sum())
        rows.append(
            {
                "horizon_minutes": int(horizon) if pd.notna(horizon) else np.nan,
                "raw_rows": raw_rows,
                "probability_gate_pass_rows": probability_rows,
                "regime_gate_pass_rows": regime_rows,
                "actionable_rows": actionable_rows,
                "probability_gate_pass_rate": _safe_div(probability_rows, raw_rows),
                "regime_gate_pass_rate": _safe_div(regime_rows, raw_rows),
                "actionable_rate": _safe_div(actionable_rows, raw_rows),
            }
        )
    return pd.DataFrame(rows)


def build_precision_by_source(predictions: pd.DataFrame, target_horizon: int) -> pd.DataFrame:
    """Measure actionable precision by source dimension for the selected horizon."""

    frame = _prepare_predictions(predictions)
    frame = frame[frame["horizon_minutes"].eq(int(target_horizon))].copy()
    if frame.empty:
        return pd.DataFrame(
            columns=["source_dimension", "actionable_predictions", "true_positives", "false_positives", "precision"]
        )
    actionable = frame[frame["is_actionable"]].copy()
    if actionable.empty:
        return pd.DataFrame(
            columns=["source_dimension", "actionable_predictions", "true_positives", "false_positives", "precision"]
        )
    rows = []
    for source_dimension, group in actionable.groupby("source_dimension", dropna=False):
        true_positives = int(group["hit_direction"].sum())
        actionable_predictions = int(len(group))
        false_positives = actionable_predictions - true_positives
        rows.append(
            {
                "source_dimension": source_dimension,
                "actionable_predictions": actionable_predictions,
                "true_positives": true_positives,
                "false_positives": false_positives,
                "precision": _safe_div(true_positives, actionable_predictions),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["precision", "true_positives", "actionable_predictions"], ascending=[False, False, False])
        .reset_index(drop=True)
    )


def evaluate_sensitivity(
    best_config: ForwardTestConfig,
    *,
    target_horizon: int,
    min_actionable_predictions: int,
) -> pd.DataFrame:
    """Evaluate one-step neighbors around the selected config."""

    base_map = asdict(best_config)
    rows = []
    for field in SENSITIVITY_FIELDS:
        choices = tuple(DEFAULT_TUNING_GRID[field])
        base_value = base_map[field]
        try:
            index = choices.index(base_value)
        except ValueError:
            continue
        for delta, label in ((-1, "down"), (1, "up")):
            neighbor_index = index + delta
            if neighbor_index < 0 or neighbor_index >= len(choices):
                continue
            updated = replace(best_config, **{field: choices[neighbor_index]})
            result = run_forward_test(updated)
            row = _tuning_row(
                f"sensitivity_{field}_{label}",
                updated,
                result,
                target_horizon=target_horizon,
                min_actionable_predictions=min_actionable_predictions,
            )
            row["sensitivity_field"] = field
            row["direction"] = label
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return _sort_tuning_rows(pd.DataFrame(rows))


def _candidate_configs(
    base_config: ForwardTestConfig,
    config: PrecisionTuningConfig,
) -> Iterable[tuple[str, ForwardTestConfig]]:
    if config.include_baseline:
        yield "baseline", base_config
    if config.grid_mode == "full":
        iterator = _full_grid_candidates(base_config)
    elif config.grid_mode == "neighbors":
        iterator = _neighbor_grid_candidates(base_config, config.base_config_path)
    else:
        raise ValueError(f"Unsupported grid_mode: {config.grid_mode}")

    if config.batch_count < 1:
        raise ValueError("batch_count must be at least 1.")
    if not 0 <= config.batch_index < config.batch_count:
        raise ValueError("batch_index must be within [0, batch_count).")

    yielded = 0
    for offset, item in enumerate(iterator):
        if offset % config.batch_count != config.batch_index:
            continue
        yielded += 1
        yield item
        if config.max_configs > 0 and yielded >= int(config.max_configs):
            break


def _full_grid_candidates(base_config: ForwardTestConfig) -> Iterable[tuple[str, ForwardTestConfig]]:
    values = [DEFAULT_TUNING_GRID[field] for field in FULL_GRID_ORDER]
    for combo in product(*values):
        updates = dict(zip(FULL_GRID_ORDER, combo))
        candidate = replace(base_config, **updates)
        yield _candidate_id(updates), candidate


def _neighbor_grid_candidates(
    base_config: ForwardTestConfig,
    base_config_path: str | Path | None,
) -> Iterable[tuple[str, ForwardTestConfig]]:
    if not base_config_path:
        raise ValueError("grid_mode='neighbors' requires --base-config-json.")
    payload = json.loads(Path(base_config_path).read_text(encoding="utf-8"))
    selected = payload.get("forward_test_config")
    if not isinstance(selected, dict):
        raise ValueError("base_config_json must contain a 'forward_test_config' object.")
    seed = replace(base_config, **_jsonable_to_forward_kwargs(selected))
    yielded: set[str] = set()
    for field in FULL_GRID_ORDER:
        choices = tuple(DEFAULT_TUNING_GRID[field])
        current = getattr(seed, field)
        if current not in choices:
            updates = {field: current}
            candidate = replace(seed, **updates)
            candidate_id = f"neighbor_{field}_{_candidate_id(updates)}"
            yielded.add(candidate_id)
            yield candidate_id, candidate
            continue
        index = choices.index(current)
        start = max(index - 1, 0)
        stop = min(index + 2, len(choices))
        for value in choices[start:stop]:
            updates = {field: value}
            candidate = replace(seed, **updates)
            candidate_id = f"neighbor_{field}_{_candidate_id(updates)}"
            if candidate_id in yielded:
                continue
            yielded.add(candidate_id)
            yield candidate_id, candidate


def _tuning_row(
    candidate_id: str,
    config: ForwardTestConfig,
    result: ForwardTestResult,
    *,
    target_horizon: int,
    min_actionable_predictions: int,
) -> dict[str, Any]:
    metrics = result.forward_metrics_by_horizon
    horizon_row: dict[str, Any]
    if metrics.empty:
        horizon_row = {}
    else:
        subset = metrics[pd.to_numeric(metrics["horizon_minutes"], errors="coerce").eq(int(target_horizon))]
        horizon_row = subset.iloc[0].to_dict() if not subset.empty else {}
    predictions = result.forward_predictions.copy()
    filter_counts = (
        predictions.get("filter_reason", pd.Series(dtype=str))
        .fillna("")
        .astype(str)
        .replace("", "passed")
        .value_counts()
        .to_dict()
        if not predictions.empty
        else {}
    )
    row = {
        "candidate_id": candidate_id,
        "target_horizon": int(target_horizon),
        "actionable_predictions": int(horizon_row.get("actionable_predictions", 0) or 0),
        "true_positives": int(horizon_row.get("true_positives", 0) or 0),
        "false_positives": int(horizon_row.get("false_positives", 0) or 0),
        "precision": _nan_to_num(horizon_row.get("precision")),
        "recall": _nan_to_num(horizon_row.get("recall")),
        "direction_accuracy_when_jump": _nan_to_num(horizon_row.get("direction_accuracy_when_jump")),
        "wrong_regime_asset": int(filter_counts.get("wrong_regime_asset", 0)),
        "low_probability": int(filter_counts.get("low_probability", 0)),
        "weak_correlation": int(filter_counts.get("weak_correlation", 0)),
        "unknown_regime": int(filter_counts.get("unknown_regime", 0)),
        "market_break_sign_flip": int(filter_counts.get("market_break_sign_flip", 0)),
        "eligible_for_selection": bool(int(horizon_row.get("actionable_predictions", 0) or 0) >= min_actionable_predictions),
        "selection_rejection_reason": "",
    }
    if not row["eligible_for_selection"]:
        row["selection_rejection_reason"] = (
            f"actionable_predictions_below_{int(min_actionable_predictions)}"
        )
    row.update(_forward_config_columns(config))
    return row


def _baseline_row(frame: pd.DataFrame) -> dict[str, Any] | None:
    subset = frame[frame["candidate_id"].astype(str).eq("baseline")]
    return subset.iloc[0].to_dict() if not subset.empty else None


def _best_row(frame: pd.DataFrame) -> dict[str, Any] | None:
    eligible = frame[frame["eligible_for_selection"].fillna(False).astype(bool)].copy()
    if eligible.empty:
        return None
    return eligible.iloc[0].to_dict()


def _sort_tuning_rows(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.copy()
    ordered["eligible_sort"] = (~ordered["eligible_for_selection"].fillna(False).astype(bool)).astype(int)
    ordered = ordered.sort_values(
        [
            "eligible_sort",
            "precision",
            "false_positives",
            "true_positives",
            "actionable_predictions",
            "candidate_id",
        ],
        ascending=[True, False, True, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return ordered.drop(columns=["eligible_sort"])


def _selection_key(row: dict[str, Any]) -> tuple[Any, ...]:
    eligible = not bool(str(row.get("selection_rejection_reason", "")).strip())
    return (
        0 if eligible else 1,
        -float(row.get("precision", -1.0)),
        int(row.get("false_positives", 10**9)),
        -int(row.get("true_positives", -1)),
        -int(row.get("actionable_predictions", 0)),
        str(row.get("candidate_id", "")),
    )


def _selection_note(best_row: dict[str, Any], baseline_row: dict[str, Any] | None) -> str:
    if best_row.get("candidate_id") == "baseline":
        return "Baseline retained because no eligible tuned config beat it on the precision-first ranking."
    if not baseline_row:
        return "Selected by precision-first ranking without a baseline row."
    return (
        f"Selected over baseline precision `{_fmt_float(baseline_row.get('precision'))}` "
        f"with actionable count `{int(baseline_row.get('actionable_predictions', 0))}`."
    )


def _plateau_failed(
    sensitivity: pd.DataFrame,
    best_row: dict[str, Any],
    baseline_row: dict[str, Any] | None,
) -> bool:
    if sensitivity is None or sensitivity.empty:
        return False
    eligible = sensitivity[sensitivity["eligible_for_selection"].fillna(False).astype(bool)].copy()
    if eligible.empty:
        return True
    best_precision = float(best_row.get("precision", 0.0))
    competitive = eligible["precision"].fillna(-1.0) >= (best_precision - 0.02)
    baseline_precision = float(baseline_row.get("precision", -1.0)) if baseline_row else -1.0
    supported = int(competitive.sum()) >= 1 and int((eligible["precision"] >= baseline_precision).sum()) >= 2
    return not supported


def _prepare_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    if predictions is None or predictions.empty:
        return pd.DataFrame()
    frame = predictions.copy()
    frame["horizon_minutes"] = pd.to_numeric(frame.get("horizon_minutes"), errors="coerce")
    frame["filter_reason"] = frame.get("filter_reason", "").fillna("").astype(str).replace("", "passed")
    frame["probability_gate_passed"] = _bool_series(frame.get("probability_gate_passed"), index=frame.index)
    frame["regime_gate_passed"] = _bool_series(frame.get("regime_gate_passed"), index=frame.index)
    frame["is_actionable"] = _bool_series(frame.get("is_actionable"), index=frame.index)
    frame["hit_direction"] = _bool_series(frame.get("hit_direction"), index=frame.index)
    frame["source_dimension"] = frame.get("source_dimension", "").fillna("").astype(str)
    frame["regime_label"] = frame.get("regime_label", "").fillna("").astype(str)
    return frame


def _bool_series(values: object, *, index: pd.Index) -> pd.Series:
    if values is None:
        return pd.Series(False, index=index, dtype=bool)
    series = values if isinstance(values, pd.Series) else pd.Series(values)
    if series.dtype == bool:
        return series.reindex(index).fillna(False)
    return series.reindex(index).astype(str).str.lower().isin(["true", "1", "yes"])


def _forward_config_columns(config: ForwardTestConfig) -> dict[str, Any]:
    values = asdict(config)
    return {
        "asset_shock_quantile": float(values["asset_shock_quantile"]),
        "probability_gate_quantile": float(values["probability_gate_quantile"]),
        "direction_edge_threshold": float(values["direction_edge_threshold"]),
        "rolling_window_bars": int(values["rolling_window_bars"]),
        "long_regime_window_bars": int(values["long_regime_window_bars"]),
        "min_regime_abs_corr": float(values["min_regime_abs_corr"]),
        "max_lag_minutes": int(values["max_lag_minutes"]),
        "hawkes_half_lives_minutes": _tuple_to_text(values["hawkes_half_lives_minutes"]),
        "hawkes_validation_fraction": float(values["hawkes_validation_fraction"]),
        "hawkes_min_total_events": int(values["hawkes_min_total_events"]),
    }


def _row_to_forward_kwargs(row: dict[str, Any], *, assets_dir: str | Path) -> dict[str, Any]:
    return {
        "assets_dir": str(assets_dir),
        "horizons_minutes": (15,),
        "asset_shock_quantile": float(row["asset_shock_quantile"]),
        "probability_gate_quantile": float(row["probability_gate_quantile"]),
        "direction_edge_threshold": float(row["direction_edge_threshold"]),
        "rolling_window_bars": int(row["rolling_window_bars"]),
        "long_regime_window_bars": int(row["long_regime_window_bars"]),
        "min_regime_abs_corr": float(row["min_regime_abs_corr"]),
        "max_lag_minutes": int(row["max_lag_minutes"]),
        "hawkes_half_lives_minutes": _text_to_tuple(row["hawkes_half_lives_minutes"]),
        "hawkes_validation_fraction": float(row["hawkes_validation_fraction"]),
        "hawkes_min_total_events": int(row["hawkes_min_total_events"]),
    }


def _row_to_jsonable_forward_kwargs(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "asset_shock_quantile": float(row["asset_shock_quantile"]),
        "probability_gate_quantile": float(row["probability_gate_quantile"]),
        "direction_edge_threshold": float(row["direction_edge_threshold"]),
        "rolling_window_bars": int(row["rolling_window_bars"]),
        "long_regime_window_bars": int(row["long_regime_window_bars"]),
        "min_regime_abs_corr": float(row["min_regime_abs_corr"]),
        "max_lag_minutes": int(row["max_lag_minutes"]),
        "hawkes_half_lives_minutes": list(_text_to_tuple(row["hawkes_half_lives_minutes"])),
        "hawkes_validation_fraction": float(row["hawkes_validation_fraction"]),
        "hawkes_min_total_events": int(row["hawkes_min_total_events"]),
        "horizons_minutes": [15],
    }


def _jsonable_to_forward_kwargs(payload: dict[str, Any]) -> dict[str, Any]:
    out = dict(payload)
    if "hawkes_half_lives_minutes" in out:
        out["hawkes_half_lives_minutes"] = tuple(int(value) for value in out["hawkes_half_lives_minutes"])
    if "horizons_minutes" in out:
        out["horizons_minutes"] = tuple(int(value) for value in out["horizons_minutes"])
    return out


def _candidate_id(updates: dict[str, Any]) -> str:
    parts = []
    for field in FULL_GRID_ORDER:
        if field not in updates:
            continue
        parts.append(f"{field}={_slug_value(updates[field])}")
    return "|".join(parts)


def _slug_value(value: Any) -> str:
    if isinstance(value, tuple):
        return "-".join(str(int(item)) for item in value)
    if isinstance(value, float):
        return f"{value:.6g}".replace(".", "_")
    return str(value)


def _tuple_to_text(value: tuple[int, ...]) -> str:
    return ",".join(str(int(item)) for item in value)


def _text_to_tuple(value: Any) -> tuple[int, ...]:
    if isinstance(value, tuple):
        return tuple(int(item) for item in value)
    if isinstance(value, list):
        return tuple(int(item) for item in value)
    text = str(value).strip()
    if not text:
        return tuple()
    return tuple(int(item) for item in text.split(","))


def _fmt_float(value: Any) -> str:
    if value is None:
        return "nan"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "nan" if not np.isfinite(numeric) else f"{numeric:.4g}"


def _nan_to_num(value: Any) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return np.nan
    return numeric if np.isfinite(numeric) else np.nan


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
