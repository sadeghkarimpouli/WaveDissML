"""Step 1 - read waveform files and assemble 3-component events."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from . import config

FILENAME_PATTERN = re.compile(
    r"^(?P<station>[^_]+)_event_"
    r"(?P<date>\d{8})_"
    r"(?P<time>\d{6})_"
    r"(?P<component>[^.]+)\.(npy|npz)$"
)


def load_waveform_file(path) -> np.ndarray:
    """Load one 1-D waveform component from a .npy or .npz file."""
    path = Path(path)
    suffix = path.suffix.lower()

    if suffix == ".npy":
        x = np.load(path)
    elif suffix == ".npz":
        with np.load(path) as z:
            if not z.files:
                raise ValueError(f"Empty NPZ file: {path}")
            x = z[z.files[0]]
    else:
        raise ValueError(f"Unsupported file type: {path}")

    x = np.asarray(x, dtype=np.float32).squeeze()
    if x.ndim != 1:
        raise ValueError(f"Expected 1-D waveform, got {x.shape} in {path.name}")
    return x


def parse_waveform_filename(path, timezone: str = config.FILENAME_TIMEZONE):
    """Parse names such as SRT_event_20190705_201911_HHZ.npy.

    Returns a dict, or None if the name does not follow the pattern.
    The time in the file name is the S-arrival time in local fixed UTC-7.
    """
    match = FILENAME_PATTERN.match(Path(path).name)
    if match is None:
        return None

    date_str = match.group("date")
    time_str = match.group("time")
    local_time = pd.to_datetime(
        date_str + time_str, format="%Y%m%d%H%M%S"
    ).tz_localize(timezone)

    return {
        "station": match.group("station"),
        "event_id": f"{date_str}_{time_str}",
        "s_arrival_time_local_utc_minus_7": local_time,
        "s_arrival_time_utc": local_time.tz_convert("UTC"),
        "component": match.group("component"),
    }


def build_event_catalog(
    waveform_dir=config.WAVEFORM_DIR,
    station: str = config.STATION,
    component_sets=config.COMPONENT_SETS,
    verbose: bool = True,
) -> pd.DataFrame:
    """Scan a folder and return one row per complete 3-component event.

    Columns: station, event_id, s_arrival_time_utc,
    s_arrival_time_local_utc_minus_7, components, path_Z, path_N, path_E.
    Rows are sorted by time. Events without a complete component set are
    left out.
    """
    waveform_dir = Path(waveform_dir)
    if not waveform_dir.exists():
        raise FileNotFoundError(f"Waveform folder does not exist: {waveform_dir}")

    files = sorted(waveform_dir.glob("*.npy")) + sorted(waveform_dir.glob("*.npz"))

    records = []
    n_unexpected = 0
    for path in files:
        info = parse_waveform_filename(path)
        if info is None or info["station"] != station:
            n_unexpected += 1
            continue
        info["path"] = path
        records.append(info)

    if not records:
        raise ValueError(
            f"No waveform files named '{station}_event_YYYYMMDD_HHMMSS_<COMP>.npy' "
            f"were found in {waveform_dir}"
        )

    file_meta = pd.DataFrame(records)

    rows = []
    n_incomplete = 0
    for event_id, group in file_meta.groupby("event_id", sort=True):
        comp_to_path = dict(zip(group["component"], group["path"]))
        selected = next(
            (cs for cs in component_sets if all(c in comp_to_path for c in cs)),
            None,
        )
        if selected is None:
            n_incomplete += 1
            continue

        first = group.iloc[0]
        rows.append(
            {
                "station": station,
                "event_id": event_id,
                "s_arrival_time_utc": first["s_arrival_time_utc"],
                "s_arrival_time_local_utc_minus_7": first[
                    "s_arrival_time_local_utc_minus_7"
                ],
                "components": ",".join(selected),
                "path_Z": str(comp_to_path[selected[0]]),
                "path_N": str(comp_to_path[selected[1]]),
                "path_E": str(comp_to_path[selected[2]]),
            }
        )

    if verbose:
        print(f"Component files found      : {len(file_meta)}")
        print(f"Files with unexpected name : {n_unexpected}")
        print(f"Complete 3-component events: {len(rows)}")
        print(f"Incomplete events skipped  : {n_incomplete}")

    if not rows:
        raise ValueError(f"No complete 3-component events in {waveform_dir}")

    catalog = pd.DataFrame(rows)
    return catalog.sort_values("s_arrival_time_utc", kind="stable").reset_index(drop=True)


def load_event(event, n_samples: int | None = config.EXPECTED_N_SAMPLES) -> np.ndarray:
    """Load one catalog row as an array of shape (3, samples) in Z, N, E order.

    Raises ValueError if a component does not have ``n_samples`` samples
    (set ``n_samples=None`` to skip the check).
    """
    components = []
    for key in ("path_Z", "path_N", "path_E"):
        path = Path(event[key])
        x = load_waveform_file(path)
        if n_samples is not None and x.size != n_samples:
            raise ValueError(
                f"{path.name} has {x.size} samples, expected {n_samples}"
            )
        components.append(x)
    return np.stack(components, axis=0)


def preprocess(
    waveform: np.ndarray,
    sampling_rate: float = config.SAMPLING_RATE,
    highpass_hz: float | None = config.HIGHPASS_HZ,
    order: int = config.HIGHPASS_ORDER,
    zero_phase: bool = config.HIGHPASS_ZERO_PHASE,
) -> np.ndarray:
    """Detrend, remove the mean and high-pass filter a waveform.

    Works on a single component (samples,) or an event (3, samples); every
    component is processed independently along the last axis.
    """
    x = np.nan_to_num(np.asarray(waveform, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    x = signal.detrend(x, axis=-1, type="linear")
    x = x - x.mean(axis=-1, keepdims=True)

    if highpass_hz:
        sos = signal.butter(order, highpass_hz, btype="highpass", fs=sampling_rate, output="sos")
        x = signal.sosfiltfilt(sos, x, axis=-1) if zero_phase else signal.sosfilt(sos, x, axis=-1)

    return x.astype(np.float32)
