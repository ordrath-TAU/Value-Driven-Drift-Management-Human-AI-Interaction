# Bayesian Observer Drift Detection Model

This repository accompanies our publication analyzing decision modeling and human-AI trust dynamics. The code implements a Dual-Memory Bayesian Observer that detects conceptual drift in AI performance by monitoring Global (accumulated) and Working (windowed) memory deviations.

## Project Structure

The project is modularized for clarity and reproducibility:

- **`config.py`** — Contains default parameters, baseline scenarios, and configuration constants (like KL thresholds and false positive costs).

- **`models.py`** — The core mathematical engine containing the Beta distribution helpers and the `DualMemoryObserver` object class.

- **`simulations.py`** — Handles generating data streams, single-run simulations, and mass Monte Carlo (MC) analyses.

- **`plotting.py`** — Separated visualization logic using Matplotlib and Seaborn. Formatted to produce high-resolution, publication-ready images.

- **`main.py`** — The orchestration script. Running this generates the entire analytical suite, outputs CSV metrics, and renders all plots.

## Output Directories

When running the main execution script, two folders will automatically be generated in your working directory:

- **`figures/`** — Will contain Figures 2 through 7 exported as 300 DPI `.png` files suitable for IEEE/ACM layout inclusion.

- **`results/`** — Will house the Pandas DataFrames exported as `.csv` files representing Monte Carlo run aggregations and optimization sweeps.

## Installation & Requirements
All Monte Carlo simulations were executed using Python 3 in a Google Colab environment and verified locally on an Apple M4 Pro (48GB RAM). Total execution time is under 1 minute.

```bash
pip install numpy pandas matplotlib scipy seaborn
```

## Usage

Simply run the main script. The script performs single-run simulations, MC cost analyses, and optimization threshold sweeps automatically:

```bash
python main.py
```
