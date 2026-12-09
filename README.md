# rqmcnh-bench
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991900.svg)](https://doi.org/10.5281/zenodo.24991900)
[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24991899.svg)](https://doi.org/10.5281/zenodo.24991899)
[![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24993654.svg)](https://doi.org/10.5281/zenodo.24993654)

Companion software for C. Jones (2026), *Falsifying Single-Mode Quantum Computation in Neural Hardware: A Hierarchy of Operational Tests, In-Silico Benchmarks, and Electrosensory Experimental Protocols*, Zenodo, [doi:10.5281/zenodo.24993654](https://doi.org/10.5281/zenodo.24993654).
Operational falsification benchmark suite and Neurodata Without Borders (NWB 2.x) analysis toolkit accompanying:

> **Falsifying Single-Mode Quantum Computation in Neural Hardware: A Hierarchy of Operational Tests, In-Silico Benchmarks, and Electrosensory Experimental Protocols** (C. Jones, 2026)

Companion structural audit: *Realizability of the Quantum Model of Computation in Neural Hardware: An Operator-Algebraic Analysis of Cerebellum-like Sensory Pipelines* ([DOI: 10.5281/zenodo.24704884](https://doi.org/10.5281/zenodo.24704884)).

## Overview

`rqmcnh-bench` provides deterministic in-silico stress tests and turnkey NWB 2.x electrophysiology estimators for adjudicating between commuting classical linear filters ($H_0$), nonlinear biophysical neural circuits ($H_0'$), and bounded single-excitation spatial-mode Quantum Models of Computation ($H_1$, operationally isomorphic to unary $\mathbb{C}^M$ coherent wave optics):

- **Lever 1 (Sorkin Third-Order Interference):** Unbiased spike-count Sorkin estimator ($I_{ABC}$, $\kappa$, $Z_{ABC}$), scale-free Bonferroni pairwise gate ($\max Z_{\mathrm{pair}} > 2.81$), saturation/binary-readout/recurrent-loop calibration sweeps, and refractory/bursting stress tests.
- **Lever 2 (Contextuality-by-Default KCBS):** Disturbance-tolerant CbD-KCBS estimator ($S_{\mathrm{odd}}$, $\Delta_0$, $\Delta_C$, Tsirelson ceiling $4\sqrt{5} - 5$), competing-risks first-spike population race readout ($P_{11} = 0$ without lateral inhibition), and 5-mode dephasing visibility cliffs.
- **Unified Five-Neuron Microcircuits:** Mechanistically unified conductance-based circuits (asymmetric adaptive B1, sub-Tsirelson WTA B2*, super-quantum WTA B2) and unified $\mathbb{C}^5$ QMC race circuits evaluated jointly on Lever 1 + Lever 2.
- **NWB 2.x Lab Pipeline & DANDI Validation:** Works with `pynwb` or direct `h5py` ingestion, including moving-block bootstrap CIs, split-half and 4-quartile non-monotonic drift QC, zero-lag ($\pm 1.5\ \mathrm{ms}$) spike-sorting collision diagnostics, and Benjamini–Hochberg FDR control.

## Installation

Requires Python 3.10+.

```bash
pip install -e .
# Optional PyNWB + DANDI Archive support:
pip install -e ".[dandi]"
```

## Quick Start

### 1. Run In-Silico Benchmark Sweeps

```bash
python -m rqmcnh_bench.experiments.sweeps_sorkin --out-dir results_paper2/sorkin
python -m rqmcnh_bench.experiments.sweeps_kcbs --out-dir results_paper2/kcbs
```

### 2. Run Turnkey NWB 2.x Electrophysiology CLI

```bash
rqmcnh-bench inspect session.nwb
rqmcnh-bench sorkin session.nwb --mask-col sorkin_mask --block-size 10
rqmcnh-bench kcbs session.nwb --unit-ids 10 24 37 51 68 --mode first_spike_race --block-size 10
rqmcnh-bench joint session.nwb --sorkin-unit 10 --kcbs-units 10 24 37 51 68 --z-pair-crit 2.81 --block-size 10
```

### 3. Real-Data DANDI/NWB Validation

Run locally or via `notebooks/RQMCNH_DANDI_Validation.ipynb` in Google Colab:

```bash
python -m rqmcnh_bench.experiments.validate_dandi_nwb --dandiset 000017 --out-dir results_paper2/dandi
python -m rqmcnh_bench.plotting.plot_dandi_validation --in-dir results_paper2/dandi --out-dir figures_paper2
```

## License

Released under the MIT License.
