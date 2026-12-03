# Predicting Rare Heat-Wave Onsets from Station Observations

**Classical learners vs. a transformer encoder under class imbalance and overlap.**
CSC 480/680 course project.

We predict whether a heat wave will **start in the next 1–3 days** at Washington Reagan National
Airport (DCA), using the previous 21 days of daily station observations (GHCN-Daily, 1960–2025).
Onsets are rare (about 3–5% of warm-season days), and they overlap heavily with ordinary hot days.

## Research questions

| | Question |
|---|---|
| **RQ1** | Does a transformer encoder beat logistic regression, random forest and XGBoost? |
| **RQ2** | How do data complexity, class overlap and small disjuncts explain which onsets are missed? |
| **RQ3** | Do imbalance strategies (class weights, undersampling, SMOTE, focal loss) help? |
| **RQ4** | Does concept drift make a shorter, more recent training window better? |

## Main findings (DCA, test set 2015–2025)

- **RQ1:** the transformer had the highest PR-AUC (0.105, 95% CI [0.058, 0.185], 2.3× the base rate),
  ahead of logistic regression (0.085), XGBoost (0.079) and random forest (0.062). No model was
  significantly better than the persistence baseline (0.072).
- **RQ2:** onsets are hard because of overlap, not only rarity. 61 of 73 test onset days have
  kDN = 1, meaning all their nearest neighbours are non-onset days. Missed onsets are significantly
  harder than detected ones.
- **RQ3:** no imbalance strategy gave a significant gain. SMOTE tended to hurt the transformer.
- **RQ4:** the 1976–2005 training window scored best on test, but validation did not confirm this
  choice. The transformer with jitter augmentation was stable across windows.

## Repository layout

```
01_data.ipynb        download, clean, heat-wave labels, 21-day feature windows
02_analysis.ipynb    drift tests and data complexity (Pycol)
03_models.ipynb      baselines, classical models, transformer, imbalance strategies (tuning on validation)
04_results.ipynb     one section per research question; loads cached results and writes results/
common.py            all settings, data loading, evaluation, experiment runner, RQ summaries
transformer.py       encoder-only transformer (PyTorch) and its training loop
data/                cleaned data, labels, windows; data/cache/ holds trained-model results
results/             figures (fig1–fig4) and tables (table1–table4, test_events.csv)
CSC680_Project_Proposal_Leng_v2.docx   project proposal
```

## Setup

Python 3.12. Create an environment and install the packages:

```bash
conda create -n csc680-project python=3.12
conda activate csc680-project
pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost torch matplotlib \
            pycol-complexity jupyter
# macOS only, needed by XGBoost:
conda install -c conda-forge llvm-openmp
```

Versions used: numpy 2.5, pandas 3.1, scipy 1.18, scikit-learn 1.9, imbalanced-learn 0.14,
xgboost 3.4, torch 2.15, matplotlib 3.11, pycol-complexity 1.0.4.
The transformer uses Apple's MPS GPU when available and falls back to the CPU.

## How to run

Run the notebooks in order: **01 → 02 → 03 → 04**.

- **Just the results:** open `04_results.ipynb` and run all cells. It loads everything from
  `data/cache/` and finishes in under a minute.
- **From scratch:** `01_data.ipynb` downloads the two station files from NOAA
  (`https://www.ncei.noaa.gov/pub/data/ghcn/daily/by_station/`) and rebuilds `data/`.
  To retrain the models instead of loading the cache, set `RUN_SLOW = True` in `02_analysis` and
  `03_models`, or `set_run_slow(True)` in `04_results`. A full retrain takes roughly 30–60 minutes
  on a laptop.

All settings (stations, years, splits, window length, heat-wave definition, seeds) are in
`common.py`. If you change one, re-run `01_data.ipynb` first.

## Method summary

- **Labels:** a heat wave is at least 3 consecutive days above the calendar-day 90th percentile of
  daily maximum temperature (±7-day window, base period 1961–1990; Perkins & Alexander, 2013).
- **Samples:** May–September days not already inside a heat wave. The label is 1 if a heat wave
  starts 1–3 days later.
- **Inputs:** 21 days × 15 features (temperature, anomalies, precipitation, streaks, season).
  The transformer sees the sequence; the classical models see it flattened (315 features).
- **Splits by year:** train 1960–2005, validation 2006–2014, test 2015–2025.
- **Evaluation:** PR-AUC (primary), ROC-AUC, F1, MCC, and event-level recall. The decision threshold
  is tuned on validation. 95% confidence intervals and p-values come from a season (year)
  bootstrap over 5 training seeds.

## Data

NOAA GHCN-Daily, stations USW00013743 (DCA) and USW00093738 (IAD). Public domain.
