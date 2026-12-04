# WaveDissML

**Waveform dissimilarity from seismic foundation-model features.**

Track temporal changes in earthquake waveforms recorded at one station with a
seismic foundation model (SeisLM).

## Method

<img src="figures/Flowchart_v2.png" width="700">

1. All waveforms (three components Z, N, E; 30 s at 100 Hz) are amplitude-normalized.
2. Each waveform is passed through the pretrained
   [SeisLM](https://github.com/liutianlin0121/seisLM) model. The feature map of
   the model is averaged over time, giving one feature vector **F**<sub>i</sub>
   per event.
3. Every feature dimension is scaled (min-max by default). The baseline
   **F**<sub>b</sub> is the mean feature vector of the first `BASELINE_N` events.
4. The dissimilarity of event *i* is the Euclidean distance to the baseline,

   *D*<sub>i</sub> = sqrt( Σ<sub>j</sub> ( *F*<sub>b,j</sub> − *F*<sub>i,j</sub> )² ),

   which is then smoothed with a moving average over a fixed number of events and
   plotted against time.

**Note:** dissimilarity trends depend on several analysis choices, such as the
baseline definition, the averaging of the dissimilarity trend, the normalization
and the waveform preprocessing. More details are available in the preprint:
<https://doi.org/10.22541/essoar.15008795/v1>. These choices can be changed in
[`seislm_dissimilarity/config.py`](seislm_dissimilarity/config.py) (see
[Settings](#settings)).

## Example

The example is station **SRT** before the 2019
*M*<sub>W</sub> 7.1 Ridgecrest earthquake.

The workflow has three steps, each in its own notebook:

| Step | Notebook | Input | Output |
|---|---|---|---|
| 1. Read waveforms, plot an example | [`01_read_waveforms.ipynb`](notebooks/01_read_waveforms.ipynb) | `data/waveforms/SRT/*.npy` | event catalog, waveform figures |
| 2. Extract SeisLM features, plot an example | [`02_extract_seislm_features.ipynb`](notebooks/02_extract_seislm_features.ipynb) | waveforms + pretrained SeisLM | `data/features/` |
| 3. Compute dissimilarity, plot it against time | [`03_dissimilarity.ipynb`](notebooks/03_dissimilarity.ipynb) | `data/features/` | `results/*.csv`, `figures/*.png` |

![Example waveform](figures/example_waveform_single_component.png)

*Vertical component of one event at SRT (the file in `data/example/`), as stored on
disk, before detrending, mean removal and high-pass filtering.*


## Repository layout

```
WaveDissML/
├── notebooks/                  the three steps, with figures inline
├── seislm_dissimilarity/       the code used by the notebooks
│   ├── config.py               all paths and parameters
│   ├── waveforms.py            step 1: read files, build the event catalog
│   ├── features.py             step 2: normalization and SeisLM feature extraction
│   ├── dissimilarity.py        step 3: baseline, distance, moving average
│   └── plotting.py             all figures
├── scripts/run_pipeline.py     steps 2 and 3 from the command line
├── data/                       example file, waveforms, features (see data/README.md)
├── results/                    dissimilarity tables (CSV)
└── figures/                    saved figures
```

## Installation

```bash
git clone https://github.com/<USER>/WaveDissML.git
cd WaveDissML

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

Step 2 additionally needs PyTorch and SeisLM (Python 3.11 or 3.12):

```bash
# 1. PyTorch: pick the build for your GPU at https://pytorch.org/get-started/locally/
pip install torch

# 2. SeisLM package, from the model repository (pinned to one commit)
pip install "https://huggingface.co/ltlltl2006/seislm-large/resolve/3ad2a723faeded0ca45b555c9c0ea8823affcc4f/seislm-0.2.0-py3-none-any.whl"
```

Steps 1 and 3 run without PyTorch and SeisLM.

### The SeisLM model

SeisLM is **not part of this repository** and was not developed by the authors of
this repository. It is the work of Liu et al. (2024):

- Code: <https://github.com/liutianlin0121/seisLM>
- Pretrained weights (`seislm-large`, MIT license):
  <https://huggingface.co/ltlltl2006/seislm-large/tree/3ad2a723faeded0ca45b555c9c0ea8823affcc4f>

No model file has to be downloaded by hand. The first call of
`features.load_seislm()` fetches the weights (about 360 MB) from the Hugging Face
Hub and stores them in the local Hugging Face cache (`~/.cache/huggingface`, or
the folder set by the `HF_HOME` environment variable). Later runs read the cache
and work offline. The model commit is pinned in `config.py` (`SEISLM_REVISION`),
so every user gets the same weights.

To use a local Lightning checkpoint (`.ckpt`) instead, install the SeisLM code
from GitHub and set

```bash
export SEISLM_CHECKPOINT=/path/to/checkpoint.ckpt
```

## Data

The waveforms are available through the Southern California Earthquake Data
Center (SCEDC, <https://doi.org/10.7909/C3WD3xH1>).

Current waveforms are cropped baed on unassociated AI-driven picks. They are
centered on S-pick with 10 s before and 20 s after. Also, they may contain 
false detection and/or noise. 

Put the waveform files in `data/waveforms/SRT/`. File naming and format are
described in [`data/README.md`](data/README.md).

### Using other waveform data or formats

The workflow does not depend on how the waveforms are stored. The folder layout
and the `.npy` files used here are only one example; miniSEED, SAC, HDF5 or any
other format can be used, as long as each event is converted to the input
expected by SeisLM before step 2:

- a `float32` NumPy array of shape **(3, n_samples)** per event
  (stacked to `(n_events, 3, n_samples)` for the model),
- components in the order **Z, N, E**,
- sampled at **100 Hz** (resample other rates first),
- the same window length for all events (here 3000 samples = 30 s),
- one time per event (here the S-arrival time) for the time axis of the
  dissimilarity curve.

Only `seislm_dissimilarity/waveforms.py` (reading files and building the event
table) has to be adapted for another format. Feature extraction and
dissimilarity (steps 2 and 3) stay unchanged.

## Usage

### Notebooks

```bash
jupyter lab notebooks/
```

Run the notebooks in order: 01, 02, 03. The first part of notebook 01 works with
the example file shipped in `data/example/`; everything else needs the waveforms.
If `data/features/` already holds the feature files, notebook 03 can be run on its
own.

### Command line

```bash
python scripts/run_pipeline.py                         # features + dissimilarity
python scripts/run_pipeline.py --steps dissimilarity   # dissimilarity only
```

## Settings

All parameters are in [`seislm_dissimilarity/config.py`](seislm_dissimilarity/config.py).
The most important ones:

| Parameter | Default | Meaning |
|---|---|---|
| `STATION` | `"SRT"` | station code in the file names |
| `SEISLM_MODEL_ID` | `"ltlltl2006/seislm-large"` | model repository on the Hugging Face Hub |
| `SEISLM_REVISION` | `3ad2a72…` | pinned commit of the model repository |
| `PREPROCESS_WAVEFORMS` | `True` | detrend, remove the mean and high-pass filter every waveform before SeisLM; set to `False` if the files are already preprocessed |
| `NORMALIZATION` | `"peak"` | `"peak"`: event peak scaled to `NORMALIZATION_PEAK` (20000); `"zscore"`: each component demeaned and divided by its standard deviation, as on the SeisLM model card |
| `REPLACE_PRE_S_WITH_BASELINE` | `True` | overwrite the first `PRE_S_SECONDS` of each waveform with the baseline waveform, so that inputs differ only in the coda |
| `PRE_S_SECONDS` | `12.0` | length of that replaced part |
| `SKIP_FIRST_N_EVENTS` | `20` | events dropped at the start of the record |
| `KEEP_ONLY_BEFORE_MAINSHOCK` | `False` | discard events after the mainshock |
| `FEATURE_SCALING` | `"minmax"` | `"minmax"`, `"standard"` or `"none"` |
| `BASELINE_N` | `20` | number of events averaged for the baseline |
| `SHIFT_MINIMUM_TO_ZERO` | `True` | subtract the smallest dissimilarity |
| `MOVING_AVERAGE_WINDOW` | `50` | integer = events, string such as `"1D"` = time window |
| `DAILY_SMOOTHING_DAYS` | `7` | running mean applied to the daily curve |

Notes on these choices:

- Feature scaling and the zero shift use all retained events, so a value in the
  curve depends on the whole selected record, not only on earlier events.
- The baseline is the first `BASELINE_N` events *after* `SKIP_FIRST_N_EVENTS`
  have been dropped.
- File-name times are read as fixed UTC-7 and converted to UTC.

## Outputs

| File | Content |
|---|---|
| `data/features/SRT_metadata.csv` | event table (id, S-arrival time, components) |
| `data/features/SRT_seislm_features.npy` | feature matrix, events x features |
| `results/SRT_dissimilarity.csv` | dissimilarity and moving average of every event |
| `results/SRT_dissimilarity_daily.csv` | daily, normalized and smoothed curve |
| `figures/SRT_dissimilarity*.png` | dissimilarity against time |

## Citation

If you use this code or the dissimilarity measure, please cite the following
papers (currently under review; the entries will be updated on publication):

- Karimpouli, S., Martínez-Garzón, P., Tilmann, F., Núñez-Jara, S., Dresen, G., &
  Bohnhoff, M. (2026). Decoding Seismic Damage Evolution of Fault Environments
  using Foundation Models, *Journal of Geophysical Research: Solid Earth*, *Under review*.
- Karimpouli, S., Martínez-Garzón, P., Acarel, D., Ben-Zion, Y., Peng, Z., Dresen, G.,
  Dokmanić, I., & Bohnhoff, M. (2026). Foundation Model Features Quantify Fault
  Damage and Healing from Repeating Earthquakes, *Communications Earth & Environment*, *Under review*.
- Karimpouli, S., Ben-Zion, Y., Núñez-Jara, S., Ju, F., Zhang, X., Meng, H., &
  Martínez-Garzón, P. (2026). Pre-, co- and post-mainshock changes of coda waves 
  in the crust: Decoding with machine learning, *Earth and Planetary Science Letters*,  *Under review*.
  Preprint at: DOI: <https://doi.org/10.22541/essoar.15008795/v1>

Please also cite the SeisLM model, on which the features are based:

- Liu, T., Münchmeyer, J., Laurenti, L., Marone, C., de Hoop, M. V., &
  Dokmanić, I. (2024). SeisLM: a Foundation Model for Seismic Waveforms.
  arXiv:2410.15765. <https://doi.org/10.48550/arXiv.2410.15765>

## License

The code in this repository is under the MIT license, see [`LICENSE`](LICENSE).
SeisLM and its pretrained weights are not part of this repository. They are
distributed by their authors under the MIT license (Copyright (c) 2024 Tianlin
Liu); the notice is reproduced at the end of [`LICENSE`](LICENSE).
