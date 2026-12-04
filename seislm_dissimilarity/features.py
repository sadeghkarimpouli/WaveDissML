"""Step 2 - extract mean-pooled SeisLM features.

SeisLM is the work of Liu et al. (2024), https://github.com/liutianlin0121/seisLM.
The pretrained model is downloaded from the Hugging Face Hub at run time and
is not part of this repository.

torch and seisLM are imported inside the functions, so the rest of the
package (reading waveforms, dissimilarity, plots) works without them.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .waveforms import load_event, preprocess


def normalize_for_seislm(
    waveform_3c: np.ndarray,
    method: str = config.NORMALIZATION,
    peak: float = config.NORMALIZATION_PEAK,
) -> np.ndarray:
    """Clean and amplitude-normalize a waveform of shape (3, samples).

    "peak"  : one scale factor for all three components (their relative
              amplitudes are preserved); the absolute peak becomes ``peak``.
    "zscore": every component is demeaned and divided by its population
              standard deviation, as described on the SeisLM model card.
    """
    waveform_3c = np.asarray(waveform_3c, dtype=np.float32)
    waveform_3c = np.nan_to_num(waveform_3c, nan=0.0, posinf=0.0, neginf=0.0)

    if method == "peak":
        max_val = np.max(np.abs(waveform_3c))
        if max_val > 0:
            waveform_3c = waveform_3c / max_val * peak
        return waveform_3c

    if method == "zscore":
        waveform_3c = waveform_3c - waveform_3c.mean(axis=-1, keepdims=True)
        std = waveform_3c.std(axis=-1, keepdims=True)
        std = np.where(std == 0, 1.0, std) + 1e-10
        return (waveform_3c / std).astype(np.float32)

    raise ValueError(f"method must be 'peak' or 'zscore'; received {method!r}")


def prepare_waveform(
    waveform_3c: np.ndarray, apply_preprocessing: bool = config.PREPROCESS_WAVEFORMS
) -> np.ndarray:
    """Raw (3, samples) event -> SeisLM input.

    Detrend, mean removal and high-pass filter (unless switched off),
    followed by the amplitude normalization.
    """
    if apply_preprocessing:
        waveform_3c = preprocess(waveform_3c)
    return normalize_for_seislm(waveform_3c)


def get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class SeisLMEncoder:
    """Pretrained SeisLM model with one method: waveforms -> feature map."""

    def __init__(self, model, device: str, source: str, from_checkpoint: bool = False):
        self.model = model
        self.device = device
        self.source = source
        self.from_checkpoint = from_checkpoint

    def hidden(self, batch: np.ndarray):
        """(events, 3, samples) array -> (events, time frames, features) tensor."""
        import torch

        tensor = torch.as_tensor(batch, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            if self.from_checkpoint:
                output = self.model.wav2vec2(
                    input_values=tensor, output_hidden_states=True
                )
                return output.hidden_states[-1]

            from seisLM import encode

            return encode(self.model, tensor)

    def __repr__(self):
        return f"SeisLMEncoder(source={self.source!r}, device={self.device!r})"


def load_seislm(
    model_id: str = config.SEISLM_MODEL_ID,
    revision: str | None = config.SEISLM_REVISION,
    checkpoint_path=config.SEISLM_CHECKPOINT,
    device: str | None = None,
) -> SeisLMEncoder:
    """Load the pretrained SeisLM model in evaluation mode.

    Default: the published model is downloaded from the Hugging Face Hub
    (once; later calls read the local Hugging Face cache). Nothing is
    stored in this repository.

    If ``checkpoint_path`` is given, a local Lightning checkpoint (.ckpt)
    is loaded instead; this needs the seisLM GitHub code.
    """
    device = device or get_device()

    if checkpoint_path:
        from seisLM.model.foundation.pretrained_models import LitMultiDimWav2Vec2

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"SeisLM checkpoint not found: {checkpoint_path}")
        lightning_model = LitMultiDimWav2Vec2.load_from_checkpoint(
            str(checkpoint_path), map_location=device, weights_only=False
        )
        model = lightning_model.model.to(device)
        model.eval()
        return SeisLMEncoder(model, device, str(checkpoint_path), from_checkpoint=True)

    from seisLM import load_pretrained

    model = load_pretrained(model_id, revision=revision)
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    return SeisLMEncoder(model, device, f"{model_id}@{revision or 'main'}")


def last_hidden_state(model: SeisLMEncoder, waveform_3c: np.ndarray, device=None) -> np.ndarray:
    """Return the feature map of one normalized waveform.

    Output shape is (time frames, feature dimension). Its mean over the
    time frames is the feature vector used for the dissimilarity.
    """
    hidden = model.hidden(np.asarray(waveform_3c)[None, :, :])
    return hidden.squeeze(0).cpu().numpy().astype(np.float32)


def _embed_batch(model: SeisLMEncoder, batch: np.ndarray, device=None) -> np.ndarray:
    return model.hidden(batch).mean(dim=1).cpu().numpy().astype(np.float32)


def extract_features(
    catalog: pd.DataFrame,
    model: SeisLMEncoder | None,
    device: str | None = None,
    batch_size: int = config.BATCH_SIZE,
    n_samples: int = config.EXPECTED_N_SAMPLES,
    apply_preprocessing: bool = config.PREPROCESS_WAVEFORMS,
    replace_pre_s_with_baseline: bool = config.REPLACE_PRE_S_WITH_BASELINE,
    pre_s_seconds: float = config.PRE_S_SECONDS,
    sampling_rate: float = config.SAMPLING_RATE,
    embed_fn=None,
    verbose: bool = True,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Extract one feature vector per event of the catalog.

    Returns (metadata, features). ``features`` has shape
    (events, feature dimension) and its rows match the metadata rows.
    Events that cannot be read or have the wrong length are skipped.

    ``embed_fn(batch) -> features`` replaces the SeisLM forward pass; it
    exists so the loop can be tested without the model.
    """
    if embed_fn is None:
        embed_fn = lambda batch: _embed_batch(model, batch)

    n_prefix = int(round(pre_s_seconds * sampling_rate))
    baseline_prefix = None

    kept_rows, zero_counts, feature_blocks = [], [], []
    batch = []

    def flush():
        if batch:
            feature_blocks.append(embed_fn(np.stack(batch, axis=0)))
            batch.clear()

    n_total = len(catalog)
    for i in range(n_total):
        event = catalog.iloc[i]
        try:
            waveform = prepare_waveform(load_event(event, n_samples), apply_preprocessing)
        except Exception as exc:
            print(f"Skipping event {event['event_id']}: {exc}")
            continue

        if replace_pre_s_with_baseline:
            if baseline_prefix is None:
                baseline_prefix = waveform[:, :n_prefix].copy()
            else:
                waveform[:, :n_prefix] = baseline_prefix

        kept_rows.append(i)
        zero_counts.append(int(np.count_nonzero(waveform == 0)))
        batch.append(waveform)

        if len(batch) == batch_size:
            flush()
        if verbose and ((i + 1) % 1000 == 0 or (i + 1) == n_total):
            print(f"processed {i + 1}/{n_total} events")

    flush()

    if not feature_blocks:
        raise ValueError("No event could be processed")

    features = np.concatenate(feature_blocks, axis=0)

    meta = catalog.iloc[kept_rows].reset_index(drop=True)
    meta = meta[
        [
            "station",
            "event_id",
            "s_arrival_time_utc",
            "s_arrival_time_local_utc_minus_7",
            "components",
        ]
    ].copy()
    meta["component_order"] = "Z,N,E"
    meta["n_samples"] = n_samples
    meta["n_zero_samples"] = zero_counts
    return meta, features


def feature_paths(feature_dir=config.FEATURE_DIR, station: str = config.STATION):
    feature_dir = Path(feature_dir)
    return (
        feature_dir / f"{station}_metadata.csv",
        feature_dir / f"{station}_seislm_features.npy",
    )


def save_features(meta, features, feature_dir=config.FEATURE_DIR, station=config.STATION):
    meta_path, feature_path = feature_paths(feature_dir, station)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(meta_path, index=False)
    np.save(feature_path, features)
    return meta_path, feature_path


def load_features(feature_dir=config.FEATURE_DIR, station=config.STATION):
    """Read the metadata table and the feature matrix of one station."""
    meta_path, feature_path = feature_paths(feature_dir, station)
    for path in (meta_path, feature_path):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} not found. Run notebook 02 (feature extraction) first."
            )
    meta = pd.read_csv(meta_path)
    features = np.load(feature_path)
    if features.ndim != 2 or len(meta) != features.shape[0]:
        raise ValueError(
            f"Metadata ({len(meta)} rows) and features {features.shape} do not match"
        )
    return meta, features
