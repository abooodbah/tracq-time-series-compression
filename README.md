# TRACQ

Code and measured results for my paper "A Novel Approach to Multivariate
Time Series Analysis Using Adaptive Compression and Quantization". The paper is
under revision at IEEE Transactions on Big Data.

TRACQ (`tracq/lattice.py`) encodes multivariate time series as integer grids:
a per-variable arcsinh or linear transform, an error-bounded quantization
lattice, drift-free integer differencing with escape coding, per-row
predictor selection, and Zstandard coding. Reconstruction is exact integer
accumulation, so the pointwise bound holds at any horizon. `tracq/` also
holds the naive percentage-differencing ablation and its CLI.

## Use

```bash
pip install -r requirements.txt
```

```python
from tracq import lattice
blob, grid, header = lattice.encode(data, eps=1e-3, mode="abs", predictors="bank")
recon, header = lattice.decode(blob)   # |recon - data| <= eps * range_i
```

The byte layout of the container is in [`docs/container_format.md`](docs/container_format.md).

## Results

`scripts/` holds the experiments and `paper_results/` the measurements they wrote.
Paths below are relative to `paper_results/lattice/revision/` unless they start
with `paper_results/`. Error and size numbers are deterministic; throughput
depends on the hardware.

| In the paper or supplement | Script | Result |
|---|---|---|
| Error bound on every channel (Tables S3 to S7) | `per_channel_stats.py`, `per_channel_relbound.py` | `per_channel.json`, `per_channel_relbound.json` |
| Arcsinh scale sensitivity (Section III-B) | `arcsinh_sensitivity.py` | `arcsinh_sensitivity.json` |
| Table V, Parquet rows | `v14_d_parquet.py` | `v14/D_PARQUET_PLA/parquet_table5.json` |
| SZ3 size without the HDF5 wrapper | `sz3_overhead_wsl.py` | `sz3_overhead.json`, `sz3_payload_iso.json` |
| Figs. 6 to 8, 30 timed runs | `repeat_bench.py`, `repeat_bench_numba.py`, `stream_rss.py`, `throughput_select.py` | `stampede3_repeat_bench/` |
| Anomaly detection on SMD (Table VI, Fig. 14, Table S10) | `smd_screening.py`, `screening_controls.py`, `fig14_smd.py` | `smd_screening.json`, `screening_controls_smd.json` |
| Anomaly detection on MetroPT-3 (Table VII, Table S11) | `metropt_chrono.py`, `metropt_autoencoder.py`, `screening_controls.py` | `metropt_chrono.json`, `metropt_autoencoder.json`, `screening_controls_metropt.json` |
| Activity classification on UCI HAR (Section V-K) | `har_classification.py` | `har_classification.json`, `har_classification_ls6.json` |
| Traffic and Solar-Energy (Section V-M, Table S3) | `highdim_bakeoff/` | `highdim_bakeoff/` |
| Fig. 16 and the terabyte run, 30 runs | `scaling_study.py`, `scaling_long.py`, `terabyte_stream.py` | `stampede3_scaling30/`, `stampede3_scaling_long/`, `stampede3_tb30/` |
| Matched per-channel bound (Table S12) and PNG view (Table S9) | `v14c_matched_bench.py`, `v14c_sz3_bench.py` | `matched_bench.json`, `sz3_bench.json` |
| Matched global RMSE per channel (Table S13) | `v14_rd_local.py`, `v14_rd_sz3_wsl.py`, `v14_rd_tables.py` | `v14/A_RD/` |
| Escapes, header share (Tables S8, S14) | `v14_png_escape.py`, `v14_header_share.py`, `v14_escape_per_var.py` | `v14/B_PNG_ESC_MEM/`, `v14/B_REL/` |

`render_revision_figs.py` (Figs. 6 to 9, 12, 15 and 16), `fig14_smd.py` and
`render_paper_figs.py` (the other figures) draw from these files. The printed
figures plot the same data with adjusted text sizes.

### Data

The three UCI slices are in `data/processed/`. The other datasets are downloaded
from their sources, which the paper cites, and passed to the scripts as described
at the top of each one: MetroPT-3 goes in `data/raw/metropt3/`; SMD, UCI HAR,
Traffic and Solar-Energy are given as paths. `highdim_bakeoff/prep_dataset.py`
cuts the last 10,000 steps of Traffic and Solar-Energy. The ZFP and
SZ3 results for these two sets use the default tolerance grids (`--scale 1`). The
reported medians are taken over the RMSE range each pair of codecs shares, and
`traffic_matched.json` and `solar_matched.json` list the ratio at every point.
In `matched_bench.json` and `sz3_bench.json`, the `ucifull/` entries repeat the
5,000-step inputs.

## Tests

```bash
python -m pytest
```

Run with `PYTHONNOUSERSITE=1` if a user-site NumPy conflicts with the
environment's; SZ3 runs through `hdf5plugin` on Linux (WSL works).
