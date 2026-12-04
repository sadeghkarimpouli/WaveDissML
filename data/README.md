# Data

```
data/
├── example/     one component file shipped with the repository (notebook 01, part 1)
├── waveforms/
│   └── SRT/     put the waveform files here (not tracked by git)
└── features/    written by notebook 02, read by notebook 03
```

## Waveform files

One NumPy file per component and event:

```
<STATION>_event_<YYYYMMDD>_<HHMMSS>_<COMPONENT>.npy
SRT_event_20190705_201911_HHZ.npy
```

- `<YYYYMMDD>_<HHMMSS>` is the S-arrival time in local fixed UTC-7.
- Each file is a 1-D array of 3000 samples (30 s at 100 Hz). Detrending, mean removal
  and the 1 Hz high-pass filter are applied by the workflow (`PREPROCESS_WAVEFORMS`). `.npz` files are also
  accepted; the first array in the file is used.
- An event is used when one complete component set is present:
  `EHZ, EH1, EH2` or `HHZ, HHN, HHE` (read in Z, N, E order).


## Feature files

| File | Content |
|---|---|
| `features/SRT_seislm_features.npy` | array (events x feature dimension), float32 |
| `features/SRT_metadata.csv` | one row per event, same order as the array |

With these two files notebook 03 runs without the waveforms and without SeisLM.
