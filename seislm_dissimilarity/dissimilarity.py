"""Step 3 - dissimilarity of every event relative to a baseline."""

import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from . import config


def scale_features(features: np.ndarray, method: str = config.FEATURE_SCALING) -> np.ndarray:
    """Scale every feature dimension independently."""
    if method == "minmax":
        return MinMaxScaler().fit_transform(features)
    if method == "standard":
        return StandardScaler().fit_transform(features)
    if method == "none":
        return features.astype(np.float64, copy=True)
    raise ValueError(
        f"method must be 'minmax', 'standard' or 'none'; received {method!r}"
    )


def compute_dissimilarity(
    meta: pd.DataFrame,
    features: np.ndarray,
    *,
    time_column: str = "s_arrival_time_utc",
    skip_first_n: int = config.SKIP_FIRST_N_EVENTS,
    start_time=config.START_TIME,
    end_time=config.END_TIME,
    only_before_mainshock: bool = config.KEEP_ONLY_BEFORE_MAINSHOCK,
    mainshock_utc: pd.Timestamp = config.MAINSHOCK_UTC,
    scaling: str = config.FEATURE_SCALING,
    baseline_n: int = config.BASELINE_N,
    normalize_by_dimension: bool = config.NORMALIZE_DISTANCE_BY_DIMENSION,
    shift_minimum_to_zero: bool = config.SHIFT_MINIMUM_TO_ZERO,
    moving_average_window=config.MOVING_AVERAGE_WINDOW,
    moving_average_min_periods: int = config.MOVING_AVERAGE_MIN_PERIODS,
) -> pd.DataFrame:
    """Euclidean distance of every event to the mean of the first events.

    Steps: sort by time -> drop the first ``skip_first_n`` events -> time
    selection -> scale each feature dimension -> baseline = mean of the
    first ``baseline_n`` events -> Euclidean distance -> moving average.

    Returns one row per retained event with the columns event_time_utc,
    dissimilarity, dissimilarity_ma, is_baseline_event and
    days_to_mainshock (plus the metadata columns).
    """
    features = np.asarray(features)
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D (events x features), got {features.shape}")
    if len(meta) != features.shape[0]:
        raise ValueError(
            f"metadata has {len(meta)} rows but features has {features.shape[0]}"
        )

    meta = meta.reset_index(drop=True).copy()
    meta["event_time_utc"] = pd.to_datetime(meta[time_column], utc=True, errors="coerce")

    # Remove rows without a valid time or with non-finite features.
    keep = meta["event_time_utc"].notna().to_numpy() & np.isfinite(features).all(axis=1)
    if not keep.all():
        warnings.warn(f"Dropping {int((~keep).sum())} events with invalid time or features")
    meta, features = meta.loc[keep].reset_index(drop=True), features[keep]

    # Chronological order.
    order = np.argsort(meta["event_time_utc"].to_numpy(), kind="stable")
    meta, features = meta.iloc[order].reset_index(drop=True), features[order]

    # Event selection.
    mask = np.ones(len(meta), dtype=bool)
    mask[: int(skip_first_n)] = False
    if start_time is not None:
        mask &= (meta["event_time_utc"] >= pd.to_datetime(start_time, utc=True)).to_numpy()
    if end_time is not None:
        mask &= (meta["event_time_utc"] <= pd.to_datetime(end_time, utc=True)).to_numpy()
    if only_before_mainshock:
        mask &= (meta["event_time_utc"] < mainshock_utc).to_numpy()
    meta, features = meta.loc[mask].reset_index(drop=True), features[mask]

    if len(meta) == 0:
        raise ValueError("No events remain after the selection")

    # Scaling, baseline and distance.
    scaled = scale_features(np.asarray(features, dtype=np.float32), scaling)

    n_base = min(int(baseline_n), len(meta))
    if n_base <= 0:
        raise ValueError("The baseline must contain at least one event")
    if n_base < baseline_n:
        warnings.warn(
            f"Requested {baseline_n} baseline events, only {n_base} are available"
        )

    baseline_vector = scaled[:n_base].mean(axis=0)
    dissimilarity = np.linalg.norm(scaled - baseline_vector, axis=1)

    if normalize_by_dimension:
        dissimilarity = dissimilarity / np.sqrt(scaled.shape[1])
    if shift_minimum_to_zero:
        dissimilarity = dissimilarity - dissimilarity.min()

    meta["dissimilarity"] = dissimilarity
    meta["is_baseline_event"] = np.arange(len(meta)) < n_base
    meta["days_to_mainshock"] = (
        meta["event_time_utc"] - mainshock_utc
    ).dt.total_seconds() / 86400.0

    # Moving average: integer = number of events, string = time window.
    indexed = meta.set_index("event_time_utc")
    meta["dissimilarity_ma"] = (
        indexed["dissimilarity"]
        .rolling(window=moving_average_window, min_periods=moving_average_min_periods)
        .mean()
        .to_numpy()
    )

    front = ["event_time_utc", "dissimilarity", "dissimilarity_ma",
             "is_baseline_event", "days_to_mainshock"]
    return meta[front + [c for c in meta.columns if c not in front]]


def daily_curve(
    result: pd.DataFrame,
    frequency: str = config.DAILY_FREQUENCY,
    normalize: bool = config.NORMALIZE_DAILY_CURVE,
    smoothing_days: int | None = config.DAILY_SMOOTHING_DAYS,
    mainshock_utc: pd.Timestamp = config.MAINSHOCK_UTC,
) -> pd.DataFrame:
    """Resample the moving average to a regular time grid.

    Gaps inside the record are interpolated in time. With ``normalize``
    the curve is min-max scaled to [0, 1]; ``smoothing_days`` adds a
    running mean over that many grid points.
    """
    series = (
        result.set_index("event_time_utc")["dissimilarity_ma"]
        .sort_index()
        .resample(frequency)
        .mean()
        .interpolate(method="time", limit_area="inside")
    )

    if normalize:
        low, high = series.min(), series.max()
        series = (series - low) / (high - low) if high > low else series * 0.0

    out = pd.DataFrame({"dissimilarity": series})
    if smoothing_days:
        out["dissimilarity_smoothed"] = (
            series.rolling(int(smoothing_days), min_periods=1).mean()
        )
    out["days_to_mainshock"] = (out.index - mainshock_utc).total_seconds() / 86400.0
    out.index.name = "time_utc"
    return out
