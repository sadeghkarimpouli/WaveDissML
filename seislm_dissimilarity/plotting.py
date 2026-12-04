"""Figures for the three steps of the workflow."""

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

BLUE = "#257de0"
INK = "#191919"
MUTED = "#666666"
BASELINE_FILL = "#cfe3f7"

plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
        "figure.dpi": 110,
    }
)


def save_figure(fig, name: str, figure_dir=config.FIGURE_DIR, dpi: int = config.SAVE_DPI) -> Path:
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    path = figure_dir / name
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _naive_utc(times) -> pd.DatetimeIndex:
    """Timezone-aware UTC times -> naive UTC times (simplest for matplotlib)."""
    return pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_localize(None)


# ------------------------------------------------------------
# Step 1 - waveforms
# ------------------------------------------------------------
def plot_waveform(
    waveform: np.ndarray,
    labels=("Z", "N", "E"),
    title: str = "",
    sampling_rate: float = config.SAMPLING_RATE,
    s_arrival_offset: float | None = config.S_ARRIVAL_OFFSET_SECONDS,
    ylabel: str = "Amplitude (counts)",
):
    """Plot a single component (1-D array) or an event of shape (3, samples)."""
    waveform = np.atleast_2d(np.asarray(waveform))
    labels = [labels] if isinstance(labels, str) else list(labels)
    n = waveform.shape[0]
    t = np.arange(waveform.shape[1]) / sampling_rate

    fig, axes = plt.subplots(n, 1, figsize=(10, 1.9 * n + 0.9), sharex=True, squeeze=False)
    axes = axes[:, 0]
    for ax, trace, label in zip(axes, waveform, labels):
        ax.plot(t, trace, color=INK, linewidth=0.7)
        ax.text(0.995, 0.92, label, transform=ax.transAxes, ha="right", va="top",
                fontweight="bold")
        if s_arrival_offset is not None:
            ax.axvline(s_arrival_offset, color=BLUE, linestyle="--", linewidth=1.2)
        ax.set_ylabel(ylabel)
    if s_arrival_offset is not None:
        axes[0].text(s_arrival_offset, 1.02, "S", color=MUTED, ha="center", va="bottom",
                     transform=axes[0].get_xaxis_transform())
    axes[-1].set_xlabel("Time (s)")
    axes[-1].set_xlim(t[0], t[-1])
    if title:
        axes[0].set_title(title, loc="left")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------
# Step 2 - SeisLM features
# ------------------------------------------------------------
def plot_feature_example(
    waveform_3c: np.ndarray,
    hidden_state: np.ndarray,
    feature: np.ndarray | None = None,
    title: str = "",
    sampling_rate: float = config.SAMPLING_RATE,
):
    """Input waveform, SeisLM feature map and its time average for one event.

    ``hidden_state`` has shape (time frames, feature dimension);
    ``feature`` is its mean over the time frames.
    """
    hidden_state = np.asarray(hidden_state)
    if feature is None:
        feature = hidden_state.mean(axis=0)
    duration = waveform_3c.shape[1] / sampling_rate
    t = np.arange(waveform_3c.shape[1]) / sampling_rate

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), height_ratios=[1, 2.2, 1.2])

    axes[0].plot(t, waveform_3c[0], color=INK, linewidth=0.7)
    axes[0].set_xlim(0, duration)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Z (normalized)")
    axes[0].set_title(title or "SeisLM input (vertical component)", loc="left")

    limit = np.percentile(np.abs(hidden_state), 99)
    image = axes[1].imshow(
        hidden_state.T, aspect="auto", origin="lower", cmap="RdBu_r",
        vmin=-limit, vmax=limit, extent=[0, duration, 0, hidden_state.shape[1]],
        interpolation="nearest",
    )
    axes[1].grid(False)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Feature index")
    axes[1].set_title(
        f"Last hidden state: {hidden_state.shape[0]} time frames x "
        f"{hidden_state.shape[1]} features", loc="left")
    fig.colorbar(image, ax=axes[1], pad=0.01, label="Activation")

    axes[2].plot(np.arange(feature.size), feature, color=BLUE, linewidth=0.8)
    axes[2].set_xlim(0, feature.size - 1)
    axes[2].set_xlabel("Feature index")
    axes[2].set_ylabel("Mean activation")
    axes[2].set_title("Feature vector F (average over time frames)", loc="left")

    fig.tight_layout()
    return fig


def plot_feature_vector(feature: np.ndarray, title: str = ""):
    """One mean-pooled feature vector."""
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(np.arange(feature.size), feature, color=BLUE, linewidth=0.8)
    ax.set_xlim(0, feature.size - 1)
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Mean activation")
    ax.set_title(title or f"SeisLM feature vector ({feature.size} dimensions)", loc="left")
    fig.tight_layout()
    return fig


def plot_feature_matrix(features: np.ndarray, max_events: int = 2000, title: str = ""):
    """All events x all features, every feature min-max scaled to [0, 1].

    Events are in chronological order; long catalogs are subsampled
    regularly to ``max_events`` rows for display.
    """
    features = np.asarray(features, dtype=np.float64)
    low, high = features.min(axis=0), features.max(axis=0)
    scaled = (features - low) / np.where(high > low, high - low, 1.0)

    step = max(1, int(np.ceil(len(scaled) / max_events)))
    fig, ax = plt.subplots(figsize=(10, 5))
    image = ax.imshow(
        scaled[::step], aspect="auto", cmap="Blues", vmin=0, vmax=1,
        extent=[0, scaled.shape[1], len(scaled), 0], interpolation="nearest",
    )
    ax.grid(False)
    ax.set_xlabel("Feature index")
    ax.set_ylabel("Event number (chronological)")
    ax.set_title(title or f"SeisLM features of {len(features)} events", loc="left")
    fig.colorbar(image, ax=ax, pad=0.01, label="Scaled feature value")
    fig.tight_layout()
    return fig


# ------------------------------------------------------------
# Step 3 - dissimilarity
# ------------------------------------------------------------
def _ma_label(window) -> str:
    return f"{window}-event moving average" if isinstance(window, int) else f"{window} moving average"


def _mark_mainshock(ax, x, label):
    low, high = ax.get_xlim()
    if low <= (mdates.date2num(x) if isinstance(x, pd.Timestamp) else x) <= high:
        ax.axvline(x, color=INK, linestyle="--", linewidth=1.5, label=label)


def plot_dissimilarity(
    result: pd.DataFrame,
    station: str = config.STATION,
    mainshock_utc: pd.Timestamp = config.MAINSHOCK_UTC,
    mainshock_label: str = config.MAINSHOCK_LABEL,
    moving_average_window=config.MOVING_AVERAGE_WINDOW,
):
    """Dissimilarity of every event and its moving average versus time."""
    times = _naive_utc(result["event_time_utc"])
    base = times[result["is_baseline_event"].to_numpy()]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axvspan(base.min(), base.max(), color=BASELINE_FILL, linewidth=0, zorder=0,
               label=f"Baseline ({len(base)} events)")
    ax.scatter(times, result["dissimilarity"], s=6, color=BLUE, alpha=0.25,
               linewidths=0, rasterized=True, label="Single events")
    ax.plot(times, result["dissimilarity_ma"], color=INK, linewidth=2,
            label=_ma_label(moving_average_window))
    ax.set_xlim(times.min(), times.max())
    _mark_mainshock(ax, mainshock_utc.tz_localize(None), mainshock_label)

    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Dissimilarity")
    ax.set_title(f"SeisLM-feature dissimilarity, station {station}", loc="left")
    ax.legend(ncol=4, fontsize=9, loc="upper left", frameon=False)
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    return fig


def plot_dissimilarity_zoom(
    result: pd.DataFrame,
    station: str = config.STATION,
    zoom_days: float = config.ZOOM_DAYS_BEFORE_MAINSHOCK,
    mainshock_label: str = config.MAINSHOCK_LABEL,
    moving_average_window=config.MOVING_AVERAGE_WINDOW,
):
    """Full record (left) and the last days before the mainshock (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), width_ratios=[2.2, 1.0], sharey=True)
    days = result["days_to_mainshock"]

    axes[0].axvspan(-zoom_days, 0, color=BASELINE_FILL, linewidth=0, zorder=0,
                    label=f"Last {zoom_days:g} days")
    for ax, data, size in ((axes[0], result, 6), (axes[1], result[days.between(-zoom_days, 0)], 14)):
        ax.scatter(data["days_to_mainshock"], data["dissimilarity"], s=size, color=BLUE,
                   alpha=0.3, linewidths=0, rasterized=True, label="Single events")
        ax.plot(data["days_to_mainshock"], data["dissimilarity_ma"], color=INK, linewidth=2,
                label=_ma_label(moving_average_window))
        ax.set_xlabel("Days relative to mainshock")

    axes[0].set_xlim(days.min(), days.max())
    _mark_mainshock(axes[0], 0.0, mainshock_label)
    axes[0].set_ylabel("Dissimilarity")
    axes[0].set_title(f"{station}: full record", loc="left")
    axes[0].legend(fontsize=9, frameon=False, loc="upper left", ncol=2)

    axes[1].set_xlim(-zoom_days, 0)
    axes[1].set_title(f"Last {zoom_days:g} days before the mainshock", loc="left")
    fig.tight_layout()
    return fig


def plot_daily_curve(
    curve: pd.DataFrame,
    station: str = config.STATION,
    mainshock_utc: pd.Timestamp = config.MAINSHOCK_UTC,
    mainshock_label: str = config.MAINSHOCK_LABEL,
    normalized: bool = config.NORMALIZE_DAILY_CURVE,
):
    """Daily dissimilarity curve produced by ``dissimilarity.daily_curve``."""
    times = _naive_utc(curve.index)
    fig, ax = plt.subplots(figsize=(9, 4.5))

    smoothed = "dissimilarity_smoothed" in curve
    ax.plot(times, curve["dissimilarity"], color=BLUE, linewidth=1.2,
            alpha=0.6 if smoothed else 1.0, label="Daily mean")
    if smoothed:
        ax.plot(times, curve["dissimilarity_smoothed"], color=INK, linewidth=2.5,
                label="Smoothed")
    ax.set_xlim(times.min(), times.max())
    _mark_mainshock(ax, mainshock_utc.tz_localize(None), mainshock_label)

    ax.set_xlabel("Time (UTC)")
    ax.set_ylabel("Average dissimilarity (normalized)" if normalized
                  else "Moving-average dissimilarity")
    ax.set_title(f"Daily dissimilarity, station {station}", loc="left")
    ax.legend(ncol=3, fontsize=9, loc="upper left", frameon=False)
    fig.autofmt_xdate(rotation=30, ha="right")
    fig.tight_layout()
    return fig
