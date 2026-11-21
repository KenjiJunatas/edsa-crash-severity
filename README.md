# EDSA Crash Severity: Logistic Regression vs Random Forest

Code and outputs for the undergraduate thesis *Comparative Analysis of Logistic Regression and Random Forest for Predicting Injury and Fatal Crash Severity on EDSA, Metro Manila, Using MMDA Road Crash Records from 2007 to 2016* (BS Computer Science, Adamson University; Chuyat, Hines, Junatas, Rellora).

The study asks whether information known when a crash is first reported (hour, day of week, month, road segment, collision type) can separate EDSA crashes that involved injury or death from property-damage-only crashes, and whether Logistic Regression (LR) or Random Forest (RF) does this better. Models are trained on 2007–2014 records and evaluated once on 2015–2016 records.

## Data

`Road Traffic Accident Data of Epifanio delos Santos Avenue, Metro Manila (2007-2016)`, Mendeley Data, version 1 (CC BY 4.0): https://data.mendeley.com/datasets/hwbf6n4krw/1. The raw file is not committed; see `data/raw/README.md` for the download and the expected SHA-256.

## Controlled environment

- Python 3.13, packages pinned in `requirements.txt`, isolated virtual environment.
- One frozen settings file: `config/settings.yaml` (columns, outcome coding, segment rule, split, search grid, cutoff rule, seeds).
- Seed 42 for folds, models, draws, and bootstrap; Random Forest uses one worker so reruns are bit-identical.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests          # rule checks on a synthetic fixture
./run_all.sh                                 # stages 01-08 on the real data
.venv/bin/streamlit run app/dashboard.py     # local research dashboard
```

## Stages (`src/`)

| Stage | What it does | Uses test years? |
|---|---|---|
| 00 inspect | Hash, sheets, columns, value counts of the released file | — |
| 01 prepare | Outcome coding, reporting-time inputs, duplicates, year split, rare-category merge (training counts only) | assigns only |
| 02 validate | 5-fold search on 2007–2014, selection by mean validation ROC-AUC, cutoff from out-of-fold F1, config hash | No |
| 03 learning curves | 25/50/75/100% fitting sizes within folds | No |
| 04 final test | Fit on all training records, score 2015–2016 once, baselines, by-year results, writes `TEST_EVALUATED.lock` | Yes (once) |
| 05 bootstrap | 2,000 paired, outcome-stratified resamples of the fixed test predictions | Yes |
| 06 SHAP | LinearExplainer (LR) and TreeExplainer (RF), grouped by field, additivity check | Yes |
| 07 dashboard assets | Model chosen from validation only; segment × hour score grid | — |
| 08 descriptives | Counts and recorded severe shares | — |
| 09 MMARAS comparison | Rank agreement with official 2015–2016 Metro Manila MMARAS figures (collision type, hour) | descriptive |

Safeguards: stages 02–03 refuse to run after the test lock exists; stage 04 refuses to run if the config changed after stage 02; SHAP values must add up to the model output; the automated tests check the split, the counts, the metric arithmetic, the locks, and bit-identical reruns.

## Inputs deliberately excluded

`killed_*`, `injured_*`, and `DESC` (reveal the outcome); `MAIN_CAUSE` (assessed after the crash); `WEATHER` and `LIGHT` (blank for 21,768 of 22,072 records); `REPORTING_AGENCY` (describes the recorder, not the crash); coordinates and UTC time (location is represented by segment; hour uses Philippine time).

## Key results (test, 2015–2016, n = 10,438, 742 injury-or-fatal)

| | LR | RF |
|---|---|---|
| ROC-AUC | 0.657 | 0.647 |
| Average precision | 0.147 | 0.155 |

RF − LR ROC-AUC: −0.010, 95% bootstrap interval [−0.019, −0.001]. Average-precision difference: 0.008 [−0.000, 0.016]. Collision-type-only baseline: ROC-AUC 0.629. Both models identify collision type and road segment as the largest contributors. Full outputs are in `outputs/`.

## Limits

Predictive patterns in recorded 2007–2016 EDSA crashes only; not causes, not current conditions, not a dispatch tool. The EDSA file contains almost no pedestrian crashes (5 of 22,071 records list a pedestrian casualty; no hit-pedestrian type), so results do not apply to them. Collision-type and hour severity patterns match the official 2015–2016 Metro Manila MMARAS reports (Spearman 1.00 and 0.92) and the official EDSA 2024 tables (0.76 and 0.77). The file holds fewer than half of officially recorded EDSA crashes (12,635 in 2017 vs 5,528 in the file for 2016), and the official EDSA severe share rose from 6.3% (2017) to 16.9–21.5% (2022–2025), so models would need retraining for present use.

## Citation of the data

A. Blanco, “Road traffic accident data of Epifanio delos Santos Avenue, Metro Manila (2007–2016),” Mendeley Data, v1, 2019. https://data.mendeley.com/datasets/hwbf6n4krw/1
