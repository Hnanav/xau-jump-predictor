"""Directional multivariate Hawkes process for cross-asset shock excitation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from .cross_asset import DEFAULT_DIMENSIONS


HAWKES_EXCITATION_COLUMNS = [
    "status",
    "target_dimension",
    "source_dimension",
    "excitation",
    "half_life_minutes",
    "beta",
    "spectral_radius",
    "source_event_count",
    "target_event_count",
    "relation",
    "validation_supported",
    "rank",
    "blocked_reason",
]

HAWKES_FIT_COLUMNS = [
    "status",
    "model",
    "half_life_minutes",
    "beta",
    "train_loglik",
    "validation_loglik",
    "train_events",
    "validation_events",
    "spectral_radius",
    "constraint_applied",
    "validation_improvement_vs_poisson",
    "validation_improvement_vs_self",
    "selected",
    "validation_supported",
    "blocked_reason",
]

HAWKES_JUMP_CONTEXT_COLUMNS = [
    "event_id",
    "cross_asset_status",
    "top_cross_asset_driver",
    "hawkes_target_dimension",
    "hawkes_intensity_ratio",
    "hawkes_probability_15m",
    "hawkes_probability_60m",
    "blocked_reason",
]

HAWKES_TARGET_SCORE_COLUMNS = [
    "status",
    "as_of",
    "target_dimension",
    "hawkes_intensity",
    "hawkes_baseline_intensity",
    "hawkes_intensity_ratio",
    "top_hawkes_driver",
    "horizon_minutes",
    "hawkes_probability",
    "validation_supported",
    "blocked_reason",
]


@dataclass(frozen=True)
class HawkesConfig:
    half_lives_minutes: tuple[int, ...] = (15, 30, 60, 120)
    validation_fraction: float = 0.30
    spectral_radius_cap: float = 0.95
    dimensions: tuple[str, ...] = DEFAULT_DIMENSIONS
    min_total_events: int = 8


@dataclass
class HawkesModel:
    dimensions: tuple[str, ...]
    origin_time: pd.Timestamp
    end_time: pd.Timestamp
    split_minute: float
    half_life_minutes: float
    beta: float
    mu: np.ndarray
    excitation: np.ndarray
    validation_supported: bool
    status: str
    blocked_reason: str = ""


@dataclass
class HawkesFitResult:
    fit_summary: pd.DataFrame
    excitation_matrix: pd.DataFrame
    model: HawkesModel | None


def fit_directional_hawkes(
    shock_events: pd.DataFrame,
    observation_start: pd.Timestamp | None,
    observation_end: pd.Timestamp | None,
    config: HawkesConfig | None = None,
) -> HawkesFitResult:
    """Fit a shared-decay directional Hawkes model on shock timestamps."""

    config = config or HawkesConfig()
    if shock_events is None or shock_events.empty:
        return _blocked_result("blocked_missing_shock_events", "No shock events were supplied.")
    if observation_start is None or observation_end is None:
        return _blocked_result("blocked_missing_observation_window", "Observation start/end is unavailable.")

    events = _event_table(shock_events, config.dimensions, observation_start)
    start = pd.Timestamp(observation_start)
    end = pd.Timestamp(observation_end)
    total_minutes = (end - start).total_seconds() / 60.0
    if total_minutes <= 0:
        return _blocked_result("blocked_invalid_observation_window", "Observation end must be after start.")
    if len(events) < config.min_total_events:
        return _blocked_result(
            "blocked_insufficient_events",
            f"At least {config.min_total_events} shock events are required.",
        )

    validation_fraction = min(max(float(config.validation_fraction), 0.05), 0.90)
    split_minute = total_minutes * (1.0 - validation_fraction)
    validation_events = events[(events["time_minute"] > split_minute) & (events["time_minute"] <= total_minutes)]
    train_events = events[events["time_minute"] <= split_minute]
    if train_events.empty or validation_events.empty:
        return _blocked_result(
            "blocked_insufficient_train_validation_events",
            "Both train and validation windows need at least one shock event.",
        )

    dimensions = tuple(config.dimensions)
    poisson_mu = _poisson_mu(train_events, dimensions, split_minute)
    poisson_validation_ll = _loglik(
        events,
        dimensions,
        poisson_mu,
        np.zeros((len(dimensions), len(dimensions))),
        beta=1.0,
        window_start=split_minute,
        window_end=total_minutes,
    )

    fit_rows: list[dict[str, object]] = [
        {
            "status": "ok",
            "model": "poisson",
            "half_life_minutes": np.nan,
            "beta": np.nan,
            "train_loglik": _loglik(
                events,
                dimensions,
                poisson_mu,
                np.zeros((len(dimensions), len(dimensions))),
                beta=1.0,
                window_start=0.0,
                window_end=split_minute,
            ),
            "validation_loglik": poisson_validation_ll,
            "train_events": int(len(train_events)),
            "validation_events": int(len(validation_events)),
            "spectral_radius": 0.0,
            "constraint_applied": False,
            "validation_improvement_vs_poisson": 0.0,
            "validation_improvement_vs_self": np.nan,
            "selected": False,
            "validation_supported": False,
            "blocked_reason": "",
        }
    ]

    best_full: dict[str, object] | None = None
    best_self_validation = -math.inf
    best_self_by_half_life: dict[float, float] = {}
    for half_life in config.half_lives_minutes:
        beta = math.log(2.0) / float(half_life)
        self_mu, self_excitation, self_constraint = _fit_model(
            events,
            dimensions,
            beta,
            0.0,
            split_minute,
            self_only=True,
            spectral_radius_cap=config.spectral_radius_cap,
        )
        self_train_ll = _loglik(events, dimensions, self_mu, self_excitation, beta, 0.0, split_minute)
        self_validation_ll = _loglik(
            events,
            dimensions,
            self_mu,
            self_excitation,
            beta,
            split_minute,
            total_minutes,
        )
        best_self_validation = max(best_self_validation, self_validation_ll)
        best_self_by_half_life[float(half_life)] = self_validation_ll
        fit_rows.append(
            _fit_row(
                "self_hawkes",
                half_life,
                beta,
                self_train_ll,
                self_validation_ll,
                train_events,
                validation_events,
                self_excitation,
                self_constraint,
                poisson_validation_ll,
                np.nan,
                selected=False,
                validation_supported=False,
            )
        )

        mu, excitation, constraint = _fit_model(
            events,
            dimensions,
            beta,
            0.0,
            split_minute,
            self_only=False,
            spectral_radius_cap=config.spectral_radius_cap,
        )
        train_ll = _loglik(events, dimensions, mu, excitation, beta, 0.0, split_minute)
        validation_ll = _loglik(events, dimensions, mu, excitation, beta, split_minute, total_minutes)
        candidate = {
            "half_life": float(half_life),
            "beta": beta,
            "mu": mu,
            "excitation": excitation,
            "train_ll": train_ll,
            "validation_ll": validation_ll,
            "constraint": constraint,
        }
        if best_full is None or validation_ll > float(best_full["validation_ll"]):
            best_full = candidate
        fit_rows.append(
            _fit_row(
                "full_hawkes",
                half_life,
                beta,
                train_ll,
                validation_ll,
                train_events,
                validation_events,
                excitation,
                constraint,
                poisson_validation_ll,
                self_validation_ll,
                selected=False,
                validation_supported=False,
            )
        )

    if best_full is None:
        return _blocked_result("blocked_fit_failed", "No Hawkes candidate fit succeeded.")

    improvement_vs_poisson = float(best_full["validation_ll"]) - poisson_validation_ll
    improvement_vs_self = float(best_full["validation_ll"]) - best_self_validation
    validation_supported = improvement_vs_poisson > 0.0 and improvement_vs_self > 0.0
    status = "ok" if validation_supported else "ok_no_cross_asset_improvement"
    model = HawkesModel(
        dimensions=dimensions,
        origin_time=start,
        end_time=end,
        split_minute=split_minute,
        half_life_minutes=float(best_full["half_life"]),
        beta=float(best_full["beta"]),
        mu=np.asarray(best_full["mu"], dtype=float),
        excitation=np.asarray(best_full["excitation"], dtype=float),
        validation_supported=validation_supported,
        status=status,
        blocked_reason=""
        if validation_supported
        else "Full cross-asset Hawkes did not beat Poisson and self-only validation baselines.",
    )

    for row in fit_rows:
        if row["model"] == "full_hawkes" and float(row["half_life_minutes"]) == model.half_life_minutes:
            row["selected"] = True
            row["validation_supported"] = validation_supported
            row["status"] = status
            row["validation_improvement_vs_poisson"] = improvement_vs_poisson
            row["validation_improvement_vs_self"] = improvement_vs_self
            row["blocked_reason"] = model.blocked_reason
    fit_summary = pd.DataFrame(fit_rows, columns=HAWKES_FIT_COLUMNS)
    excitation_matrix = _excitation_frame(model, events)
    return HawkesFitResult(fit_summary=fit_summary, excitation_matrix=excitation_matrix, model=model)


def build_hawkes_jump_context(
    jump_events: pd.DataFrame,
    model: HawkesModel | None,
    shock_events: pd.DataFrame,
    horizons_minutes: tuple[int, ...] = (15, 60),
) -> pd.DataFrame:
    """Score Hawkes intensity state at each existing XAU jump start."""

    rows: list[dict[str, object]] = []
    if model is None:
        for _, event in jump_events.iterrows():
            rows.append(
                {
                    "event_id": event["event_id"],
                    "cross_asset_status": "blocked_missing_hawkes_model",
                    "top_cross_asset_driver": "",
                    "hawkes_target_dimension": f"xau_{event.get('direction', '')}",
                    "hawkes_intensity_ratio": np.nan,
                    "hawkes_probability_15m": np.nan,
                    "hawkes_probability_60m": np.nan,
                    "blocked_reason": "No fitted Hawkes model is available.",
                }
            )
        return pd.DataFrame(rows, columns=HAWKES_JUMP_CONTEXT_COLUMNS)

    events = _event_table(shock_events, model.dimensions, model.origin_time)
    for _, jump in jump_events.iterrows():
        target_dimension = f"xau_{jump.get('direction', '')}"
        if target_dimension not in model.dimensions:
            rows.append(
                {
                    "event_id": jump["event_id"],
                    "cross_asset_status": "blocked_unknown_target_dimension",
                    "top_cross_asset_driver": "",
                    "hawkes_target_dimension": target_dimension,
                    "hawkes_intensity_ratio": np.nan,
                    "hawkes_probability_15m": np.nan,
                    "hawkes_probability_60m": np.nan,
                    "blocked_reason": "Jump direction does not map to a Hawkes dimension.",
                }
            )
            continue
        jump_time = pd.Timestamp(jump["jump_start"])
        t = (jump_time - model.origin_time).total_seconds() / 60.0
        target_index = model.dimensions.index(target_dimension)
        contributions = _source_contributions(events, model, target_index, t)
        total_intensity = float(model.mu[target_index] + contributions.sum())
        base_intensity = float(model.mu[target_index])
        ratio = total_intensity / base_intensity if base_intensity > 0 else np.nan
        top_source = ""
        if contributions.size:
            contribution_floor = max(base_intensity * 1e-6, 1e-12)
            ranked = sorted(
                enumerate(contributions),
                key=lambda item: float(item[1]),
                reverse=True,
            )
            for source_index, value in ranked:
                if value > contribution_floor:
                    top_source = model.dimensions[source_index]
                    break
        probabilities = {
            horizon: _hawkes_probability_no_new_events(events, model, target_index, t, horizon)
            for horizon in horizons_minutes
        }
        rows.append(
            {
                "event_id": jump["event_id"],
                "cross_asset_status": model.status,
                "top_cross_asset_driver": top_source,
                "hawkes_target_dimension": target_dimension,
                "hawkes_intensity_ratio": ratio,
                "hawkes_probability_15m": probabilities.get(15, np.nan),
                "hawkes_probability_60m": probabilities.get(60, np.nan),
                "blocked_reason": model.blocked_reason,
            }
        )
    return pd.DataFrame(rows, columns=HAWKES_JUMP_CONTEXT_COLUMNS)


def score_hawkes_targets(
    model: HawkesModel | None,
    shock_events: pd.DataFrame,
    as_of_time: pd.Timestamp,
    target_dimensions: tuple[str, ...],
    horizons_minutes: tuple[int, ...] = (15, 60),
    include_events_at_as_of: bool = False,
) -> pd.DataFrame:
    """Score target Hawkes probabilities at an arbitrary as-of timestamp.

    When scoring immediately after an observed source shock, set
    ``include_events_at_as_of=True`` so same-timestamp source shocks enter the
    post-event intensity state without admitting later shocks.
    """

    as_of = pd.Timestamp(as_of_time)
    if model is None:
        rows = [
            {
                "status": "blocked_missing_hawkes_model",
                "as_of": as_of,
                "target_dimension": target_dimension,
                "hawkes_intensity": np.nan,
                "hawkes_baseline_intensity": np.nan,
                "hawkes_intensity_ratio": np.nan,
                "top_hawkes_driver": "",
                "horizon_minutes": int(horizon),
                "hawkes_probability": np.nan,
                "validation_supported": False,
                "blocked_reason": "No fitted Hawkes model is available.",
            }
            for target_dimension in target_dimensions
            for horizon in horizons_minutes
        ]
        return pd.DataFrame(rows, columns=HAWKES_TARGET_SCORE_COLUMNS)

    events = _event_table(shock_events, model.dimensions, model.origin_time)
    t = (as_of - model.origin_time).total_seconds() / 60.0
    if include_events_at_as_of:
        t += 1e-9

    rows: list[dict[str, object]] = []
    for target_dimension in target_dimensions:
        if target_dimension not in model.dimensions:
            for horizon in horizons_minutes:
                rows.append(
                    {
                        "status": "blocked_unknown_target_dimension",
                        "as_of": as_of,
                        "target_dimension": target_dimension,
                        "hawkes_intensity": np.nan,
                        "hawkes_baseline_intensity": np.nan,
                        "hawkes_intensity_ratio": np.nan,
                        "top_hawkes_driver": "",
                        "horizon_minutes": int(horizon),
                        "hawkes_probability": np.nan,
                        "validation_supported": model.validation_supported,
                        "blocked_reason": "Target dimension is not in the fitted Hawkes model.",
                    }
                )
            continue

        target_index = model.dimensions.index(target_dimension)
        contributions = _source_contributions(events, model, target_index, t)
        total_intensity = float(model.mu[target_index] + contributions.sum())
        base_intensity = float(model.mu[target_index])
        ratio = total_intensity / base_intensity if base_intensity > 0 else np.nan
        top_source = _top_contributing_source(model, contributions, base_intensity)
        for horizon in horizons_minutes:
            rows.append(
                {
                    "status": model.status,
                    "as_of": as_of,
                    "target_dimension": target_dimension,
                    "hawkes_intensity": total_intensity,
                    "hawkes_baseline_intensity": base_intensity,
                    "hawkes_intensity_ratio": ratio,
                    "top_hawkes_driver": top_source,
                    "horizon_minutes": int(horizon),
                    "hawkes_probability": _hawkes_probability_no_new_events(
                        events,
                        model,
                        target_index,
                        t,
                        int(horizon),
                    ),
                    "validation_supported": model.validation_supported,
                    "blocked_reason": model.blocked_reason,
                }
            )
    return pd.DataFrame(rows, columns=HAWKES_TARGET_SCORE_COLUMNS)


def _fit_model(
    events: pd.DataFrame,
    dimensions: tuple[str, ...],
    beta: float,
    window_start: float,
    window_end: float,
    self_only: bool,
    spectral_radius_cap: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    try:
        from scipy.optimize import minimize
    except ImportError as exc:  # pragma: no cover - scipy is part of project env
        raise RuntimeError("scipy is required for Hawkes fitting") from exc

    d = len(dimensions)
    mu = np.zeros(d, dtype=float)
    excitation = np.zeros((d, d), dtype=float)
    design = _event_design(events, dimensions, beta, window_start, window_end)
    integrals = _source_integrals(events, dimensions, beta, window_start, window_end)
    duration = max(window_end - window_start, 1e-9)
    dim_index = {dim: idx for idx, dim in enumerate(dimensions)}

    for target_idx, target_dim in enumerate(dimensions):
        target_events = design[design["dimension"].eq(target_dim)]
        x = np.vstack(target_events["features"].to_numpy()) if not target_events.empty else np.empty((0, d))
        allowed_sources = np.zeros(d, dtype=bool)
        if self_only:
            allowed_sources[target_idx] = True
        else:
            allowed_sources[:] = True
        source_indices = np.where(allowed_sources)[0]
        x_allowed = x[:, source_indices] if x.size else np.empty((0, len(source_indices)))
        integral_allowed = integrals[source_indices]
        event_count = len(target_events)
        mu_init = max(event_count / duration * 0.5, 1e-9)
        a_init = np.full(len(source_indices), 0.01, dtype=float)
        if target_idx in source_indices:
            a_init[list(source_indices).index(target_idx)] = 0.05
        initial = np.r_[mu_init, a_init]

        def objective(params: np.ndarray) -> float:
            mu_value = max(float(params[0]), 1e-12)
            a_values = np.maximum(params[1:], 0.0)
            integral = mu_value * duration + float(np.dot(a_values, integral_allowed))
            if event_count == 0:
                return integral
            intensity = mu_value + x_allowed @ a_values
            if np.any(intensity <= 0) or not np.isfinite(intensity).all():
                return 1e100
            return integral - float(np.log(intensity).sum())

        result = minimize(
            objective,
            initial,
            method="L-BFGS-B",
            bounds=[(1e-12, None), *[(0.0, spectral_radius_cap) for _ in source_indices]],
            options={"maxiter": 200, "ftol": 1e-9},
        )
        params = result.x if result.success or result.x is not None else initial
        mu[target_idx] = max(float(params[0]), 1e-12)
        for local_idx, source_idx in enumerate(source_indices):
            excitation[target_idx, source_idx] = max(float(params[local_idx + 1]), 0.0)

    radius = _spectral_radius(excitation)
    constrained = False
    if radius >= spectral_radius_cap and radius > 0:
        excitation *= (spectral_radius_cap * 0.999) / radius
        constrained = True
    return mu, excitation, constrained


def _loglik(
    events: pd.DataFrame,
    dimensions: tuple[str, ...],
    mu: np.ndarray,
    excitation: np.ndarray,
    beta: float,
    window_start: float,
    window_end: float,
) -> float:
    d = len(dimensions)
    if window_end <= window_start:
        return -math.inf
    design = _event_design(events, dimensions, beta, window_start, window_end)
    source_integrals = _source_integrals(events, dimensions, beta, window_start, window_end)
    duration = window_end - window_start
    ll = -float(mu.sum() * duration)
    for target_idx in range(d):
        ll -= float(np.dot(excitation[target_idx], source_integrals))
    dim_index = {dim: idx for idx, dim in enumerate(dimensions)}
    for _, event in design.iterrows():
        target_idx = dim_index[str(event["dimension"])]
        intensity = float(mu[target_idx] + np.dot(excitation[target_idx], event["features"]))
        if intensity <= 0 or not math.isfinite(intensity):
            return -math.inf
        ll += math.log(intensity)
    return ll


def _event_design(
    events: pd.DataFrame,
    dimensions: tuple[str, ...],
    beta: float,
    window_start: float,
    window_end: float,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    event_times = {
        dim: events.loc[events["dimension"].eq(dim), "time_minute"].to_numpy(dtype=float)
        for dim in dimensions
    }
    in_window = events[
        (events["time_minute"] > window_start) & (events["time_minute"] <= window_end)
    ].sort_values("time_minute")
    for _, event in in_window.iterrows():
        t = float(event["time_minute"])
        features = np.zeros(len(dimensions), dtype=float)
        for source_idx, source_dim in enumerate(dimensions):
            source_times = event_times[source_dim]
            cutoff = np.searchsorted(source_times, t, side="left")
            if cutoff:
                features[source_idx] = beta * np.exp(-beta * (t - source_times[:cutoff])).sum()
        rows.append({"time_minute": t, "dimension": event["dimension"], "features": features})
    return pd.DataFrame(rows, columns=["time_minute", "dimension", "features"])


def _source_integrals(
    events: pd.DataFrame,
    dimensions: tuple[str, ...],
    beta: float,
    window_start: float,
    window_end: float,
) -> np.ndarray:
    out = np.zeros(len(dimensions), dtype=float)
    for source_idx, source_dim in enumerate(dimensions):
        times = events.loc[events["dimension"].eq(source_dim), "time_minute"].to_numpy(dtype=float)
        times = times[times < window_end]
        if times.size == 0:
            continue
        lower = np.maximum(window_start, times)
        out[source_idx] = (np.exp(-beta * (lower - times)) - np.exp(-beta * (window_end - times))).sum()
    return out


def _event_table(
    shock_events: pd.DataFrame,
    dimensions: tuple[str, ...],
    origin_time: pd.Timestamp,
) -> pd.DataFrame:
    events = shock_events.copy()
    events["event_time"] = pd.to_datetime(events["event_time"], utc=True, errors="coerce")
    events = events.dropna(subset=["event_time", "dimension"])
    events = events[events["dimension"].isin(dimensions)].copy()
    events["time_minute"] = (
        events["event_time"] - pd.Timestamp(origin_time)
    ).dt.total_seconds() / 60.0
    events = events[events["time_minute"].ge(0)].sort_values(["time_minute", "dimension"])
    return events[["time_minute", "dimension"]].reset_index(drop=True)


def _poisson_mu(events: pd.DataFrame, dimensions: tuple[str, ...], train_end: float) -> np.ndarray:
    duration = max(train_end, 1e-9)
    return np.array(
        [max(int(events["dimension"].eq(dim).sum()) / duration, 1e-12) for dim in dimensions],
        dtype=float,
    )


def _fit_row(
    model: str,
    half_life: float,
    beta: float,
    train_ll: float,
    validation_ll: float,
    train_events: pd.DataFrame,
    validation_events: pd.DataFrame,
    excitation: np.ndarray,
    constraint_applied: bool,
    poisson_validation_ll: float,
    self_validation_ll: float,
    selected: bool,
    validation_supported: bool,
) -> dict[str, object]:
    return {
        "status": "ok",
        "model": model,
        "half_life_minutes": float(half_life),
        "beta": beta,
        "train_loglik": train_ll,
        "validation_loglik": validation_ll,
        "train_events": int(len(train_events)),
        "validation_events": int(len(validation_events)),
        "spectral_radius": _spectral_radius(excitation),
        "constraint_applied": constraint_applied,
        "validation_improvement_vs_poisson": validation_ll - poisson_validation_ll,
        "validation_improvement_vs_self": validation_ll - self_validation_ll
        if np.isfinite(self_validation_ll)
        else np.nan,
        "selected": selected,
        "validation_supported": validation_supported,
        "blocked_reason": "",
    }


def _excitation_frame(model: HawkesModel, events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    counts = events["dimension"].value_counts().to_dict()
    flat = []
    for target_idx, target in enumerate(model.dimensions):
        for source_idx, source in enumerate(model.dimensions):
            flat.append((target_idx, source_idx, float(model.excitation[target_idx, source_idx])))
    ranked = {
        (target_idx, source_idx): rank
        for rank, (target_idx, source_idx, _) in enumerate(
            sorted(flat, key=lambda item: item[2], reverse=True),
            start=1,
        )
    }
    for target_idx, target in enumerate(model.dimensions):
        for source_idx, source in enumerate(model.dimensions):
            rows.append(
                {
                    "status": model.status,
                    "target_dimension": target,
                    "source_dimension": source,
                    "excitation": float(model.excitation[target_idx, source_idx]),
                    "half_life_minutes": model.half_life_minutes,
                    "beta": model.beta,
                    "spectral_radius": _spectral_radius(model.excitation),
                    "source_event_count": int(counts.get(source, 0)),
                    "target_event_count": int(counts.get(target, 0)),
                    "relation": "self" if source == target else "cross",
                    "validation_supported": model.validation_supported,
                    "rank": ranked[(target_idx, source_idx)],
                    "blocked_reason": model.blocked_reason,
                }
            )
    return pd.DataFrame(rows, columns=HAWKES_EXCITATION_COLUMNS)


def _source_contributions(
    events: pd.DataFrame,
    model: HawkesModel,
    target_index: int,
    t: float,
) -> np.ndarray:
    contributions = np.zeros(len(model.dimensions), dtype=float)
    for source_idx, source in enumerate(model.dimensions):
        source_times = events.loc[events["dimension"].eq(source), "time_minute"].to_numpy(dtype=float)
        source_times = source_times[source_times < t]
        if source_times.size == 0:
            continue
        decayed = np.exp(-model.beta * (t - source_times)).sum()
        contributions[source_idx] = model.excitation[target_index, source_idx] * model.beta * decayed
    return contributions


def _top_contributing_source(
    model: HawkesModel,
    contributions: np.ndarray,
    base_intensity: float,
) -> str:
    if not contributions.size:
        return ""
    contribution_floor = max(base_intensity * 1e-6, 1e-12)
    ranked = sorted(
        enumerate(contributions),
        key=lambda item: float(item[1]),
        reverse=True,
    )
    for source_index, value in ranked:
        if value > contribution_floor:
            return model.dimensions[source_index]
    return ""


def _hawkes_probability_no_new_events(
    events: pd.DataFrame,
    model: HawkesModel,
    target_index: int,
    t: float,
    horizon_minutes: int,
) -> float:
    if horizon_minutes <= 0:
        return np.nan
    integrated = float(model.mu[target_index] * horizon_minutes)
    for source_idx, source in enumerate(model.dimensions):
        source_times = events.loc[events["dimension"].eq(source), "time_minute"].to_numpy(dtype=float)
        source_times = source_times[source_times < t]
        if source_times.size == 0:
            continue
        decayed_count = np.exp(-model.beta * (t - source_times)).sum()
        integrated += float(
            model.excitation[target_index, source_idx]
            * decayed_count
            * (1.0 - math.exp(-model.beta * horizon_minutes))
        )
    if integrated < 0 or not math.isfinite(integrated):
        return np.nan
    return 1.0 - math.exp(-integrated)


def _spectral_radius(matrix: np.ndarray) -> float:
    if matrix.size == 0:
        return 0.0
    try:
        eigenvalues = np.linalg.eigvals(matrix)
    except np.linalg.LinAlgError:
        return np.nan
    return float(np.max(np.abs(eigenvalues))) if eigenvalues.size else 0.0


def _blocked_result(status: str, reason: str) -> HawkesFitResult:
    fit_row = {col: "" for col in HAWKES_FIT_COLUMNS}
    fit_row.update({"status": status, "blocked_reason": reason, "selected": False})
    excitation_row = {col: "" for col in HAWKES_EXCITATION_COLUMNS}
    excitation_row.update({"status": status, "blocked_reason": reason})
    return HawkesFitResult(
        fit_summary=pd.DataFrame([fit_row], columns=HAWKES_FIT_COLUMNS),
        excitation_matrix=pd.DataFrame([excitation_row], columns=HAWKES_EXCITATION_COLUMNS),
        model=None,
    )
