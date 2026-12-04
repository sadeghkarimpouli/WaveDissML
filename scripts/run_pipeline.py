"""Run the workflow from the command line (no notebooks).

    python scripts/run_pipeline.py                # features + dissimilarity
    python scripts/run_pipeline.py --steps dissimilarity

All settings are read from seislm_dissimilarity/config.py.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seislm_dissimilarity import config, dissimilarity, features, plotting, waveforms


def run_features():
    catalog = waveforms.build_event_catalog()
    device = features.get_device()
    print(f"Using device: {device}")
    model = features.load_seislm(device=device)
    meta, feats = features.extract_features(catalog, model, device)
    meta_path, feature_path = features.save_features(meta, feats)
    print(f"Saved metadata: {meta_path}")
    print(f"Saved features: {feature_path} | shape={feats.shape}")


def run_dissimilarity():
    meta, feats = features.load_features()
    result = dissimilarity.compute_dissimilarity(meta, feats)
    curve = dissimilarity.daily_curve(result)

    config.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = config.RESULT_DIR / f"{config.STATION}_dissimilarity.csv"
    curve_path = config.RESULT_DIR / f"{config.STATION}_dissimilarity_daily.csv"
    result.to_csv(result_path, index=False)
    curve.to_csv(curve_path)
    print(f"Saved: {result_path}")
    print(f"Saved: {curve_path}")

    station = config.STATION
    for fig, name in (
        (plotting.plot_dissimilarity(result), f"{station}_dissimilarity.png"),
        (plotting.plot_daily_curve(curve), f"{station}_dissimilarity_daily.png"),
    ):
        print(f"Saved: {plotting.save_figure(fig, name)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--steps",
        nargs="+",
        choices=["features", "dissimilarity"],
        default=["features", "dissimilarity"],
    )
    args = parser.parse_args()

    if "features" in args.steps:
        run_features()
    if "dissimilarity" in args.steps:
        run_dissimilarity()


if __name__ == "__main__":
    main()
