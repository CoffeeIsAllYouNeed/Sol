<p align="center">
  <img src="figures/banner.png" alt="Sol" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11.9-3776AB" alt="Python 3.11.9">
  <img src="https://img.shields.io/badge/numpy-2.4.6-013243" alt="NumPy 2.4.6">
  <img src="https://img.shields.io/badge/pandas-3.1.1-150458" alt="pandas 3.1.1">
  <img src="https://img.shields.io/badge/scipy-1.17.1-8CAAE6" alt="SciPy 1.17.1">
  <img src="https://img.shields.io/badge/scikit--learn-1.9.1-F7931E" alt="scikit-learn 1.9.1">
  <img src="https://img.shields.io/badge/xgboost-3.2.0-189FDD" alt="XGBoost 3.2.0">
  <img src="https://img.shields.io/badge/lightgbm-4.7.0-9ACD32" alt="LightGBM 4.7.0">
  <img src="https://img.shields.io/badge/optuna-5.1.0-4A6EE0" alt="Optuna 5.1.0">
  <img src="https://img.shields.io/badge/matplotlib-3.11.2-11557C" alt="Matplotlib 3.11.2">
  <img src="https://img.shields.io/badge/parameters-4-a5b4fc" alt="4 parameters">
  <img src="https://img.shields.io/badge/model%20size-105%20bytes-a5b4fc" alt="105 bytes">
  <img src="https://img.shields.io/badge/hardware-CPU%20%7C%20GPU-lightgrey" alt="CPU or GPU">
</p>

# Sol Algorithm

*A lightweight forecasting algorithm that outperforms machine learning classifiers at geomagnetic storm prediction.*

## What is the Sol Algorithm?

A geomagnetic storm is a significant disturbance of Earth's magnetosphere that originates from the transfer of energy from the high-speed solar wind. The currents it drives can damage power grids, satellites, and navigation systems. Accurate forecasts enable early warnings that allow operators to safeguard infrastructure and avoid costly outages of power and communication systems. Existing machine learning approaches to storm prediction suffer from low recall, high latency and a large memory footprint. To address these limitations, we propose the Sol Algorithm, a lightweight forecasting algorithm that predicts geomagnetic storms *N* hours in advance, where the forecast horizon *N* is user-defined. Instead of learning from data, Sol models the physical drivers of a storm, namely the speed and magnetic field of the solar wind together with the state of the magnetosphere. The algorithm was validated on data from NASA's Advanced Composition Explorer (ACE) and NOAA's Deep Space Climate Observatory (DSCOVR) satellites, located at the Earth-Sun L1 Lagrangian point. It was compared with 18 machine learning classifiers from all major families, each tuned by grid search, under identical experimental conditions, using a chronological 70:20:10 split within each observation period and ten random seeds. The Sol Algorithm achieved the highest F1 score (0.6006), 45.7% higher than the best classifier, the highest precision (0.7109), 6.5% higher than the best classifier, and the highest recall (0.5199), 34.6% higher than the best classifier, and it also attained the highest accuracy. Its model occupies only 105 bytes, 85.2% less memory than the smallest classifier, and it generated forecasts 33.3 times faster than the classifier with the highest F1 score on an Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz). In a case study of the February 2022 geomagnetic storm that destroyed 38 newly launched Starlink satellites, Sol forecast 9 of the 13 storm hours 24 hours in advance.

## The Sol equation

$$
\Large S(t) = a\,\frac{V B_s}{E_y^{\max}} + b\,\frac{V B_t^{2}\sin^{2}\theta}{\varepsilon'_{\max}} + e^{-1/\tau}\,S(t-1)
$$

$$
\Large \hat{y}(t+N) = \begin{cases} 1 \ \text{(storm alert)} & \text{if } S(t) \ge S_{\mathrm{th}} \\ 0 \ \text{(no alert)} & \text{otherwise} \end{cases}
$$

Every hour, Sol estimates the energy that the solar wind delivers to the magnetosphere, adds it to a storm state that fades over time, and issues an alert for hour *t + N* when the state reaches the threshold.

<p align="center"><b>Table 1:</b> Symbols of the Sol equation and the values tuned on MagNet (N = 1).</p>

<div align="center">

| Symbol | Meaning | Value |
|:---:|:---|:---:|
| $V$ | Solar wind speed (km/s) | input |
| $B_s$ | Southward magnetic field, $-B_z$ when $B_z<0$, otherwise 0 (nT) | input |
| $B_t$, $\theta$ | Field magnitude (nT) and field angle | input |
| $E_y^{\max}$, $\varepsilon'_{\max}$ | Scaling constants from the training data | 30323.8503, 1500932.1617 |
| $a$ | Weight of the electric field term | 0.3609 |
| $b$ | Weight of the energy coupling term | 1.7691 |
| $\tau$ | Decay time of the storm state (h) | 17.7493 |
| $S_{\mathrm{th}}$ | Alert threshold | 0.6278 |

</div>

## How Sol works

<p align="center">
  <img src="figures/flowchart.png" alt="Flowchart of the Sol Algorithm" width="75%">
  <br>
  <b>Figure 1:</b> Flowchart of the Sol Algorithm.
</p>

## Results on MagNet

Sol was compared with 18 machine learning classifiers on the MagNet dataset of NASA, NOAA and CIRES. Every classifier was tuned by grid search and run with ten random seeds, and all models used the same chronological 70:20:10 split. The figures below are produced by `sol/main.ipynb`; the bars show the mean over the ten seeds and the black lines show the standard deviation.

<p align="center"><b>Table 2:</b> Sol compared with the best classifier for each metric (mean over ten seeds).</p>

<div align="center">

| Metric | Sol Algorithm | Best classifier | Difference |
|:---|:---:|:---:|:---:|
| F1 score ↑ | **0.6006** | 0.4123 (Random Forest) | +45.7% |
| Precision ↑ | **0.7109** | 0.6673 (Support Vector Machine) | +6.5% |
| Recall ↑ | **0.5199** | 0.3863 (Random Forest) | +34.6% |
| Accuracy ↑ | **0.9801** | 0.9738 (Histogram Gradient Boosting) | +0.6% |
| Run time (s) ↓ | 0.0033 | 0.0825 (Random Forest) | 25.4× faster |
| Memory (MB) ↓ | **0.0001** | 0.0007 (Logistic Regression) | 85.9% smaller |

</div>

### F1 score

The F1 score balances missed storms against false alarms, so it is the main measure of a storm forecaster. Sol reached 0.6006, while no classifier exceeded 0.4123. Because Sol has no random component, its score is identical for every seed.

<p align="center">
  <img src="results/magnet/f1_score.png" alt="F1 score comparison" width="85%">
  <br>
  <b>Figure 2:</b> F1 score comparison of Dst forecasting models.
</p>

### Precision

Precision is the share of alerts that were followed by a real storm. Sol was correct in 71% of its alerts, more often than any classifier, so it raises the fewest unnecessary warnings.

<p align="center">
  <img src="results/magnet/precision.png" alt="Precision comparison" width="85%">
  <br>
  <b>Figure 3:</b> Precision comparison of Dst forecasting models.
</p>

### Recall

Recall is the share of storm hours that were forecast. A missed storm can damage equipment, so recall matters most for operators. Sol detected 52% of the storm hours, against 39% for the best classifier.

<p align="center">
  <img src="results/magnet/recall.png" alt="Recall comparison" width="85%">
  <br>
  <b>Figure 4:</b> Recall comparison of Dst forecasting models.
</p>

### Accuracy

Only about 3% of the hours are storm hours, so every model scores above 96% accuracy and the differences are small. Sol still has the highest accuracy of all models.

<p align="center">
  <img src="results/magnet/accuracy.png" alt="Accuracy comparison" width="85%">
  <br>
  <b>Figure 5:</b> Accuracy comparison of Dst forecasting models.
</p>

### Run time

Run time is the time needed to forecast the whole test portion. Sol needs a few milliseconds, 25.4 times less than Random Forest, the classifier with the highest F1 score. A few simple linear models are faster, but their F1 scores are far lower.

<p align="center">
  <img src="results/magnet/avg_run_time.png" alt="Run time comparison" width="85%">
  <br>
  <b>Figure 6:</b> Run time comparison of Dst forecasting models.
</p>

### Memory

Memory is the size of the stored model. Sol stores only its four parameters, 105 bytes in total, which is the smallest model in the comparison. Random Forest needs about 93 MB and Extra Trees about 348 MB.

<p align="center">
  <img src="results/magnet/avg_space.png" alt="Memory comparison" width="85%">
  <br>
  <b>Figure 7:</b> Memory comparison of Dst forecasting models.
</p>

### Number of parameters

Published Dst forecasting models contain between 34,354 and about 62.69 million parameters. Sol contains four.

<p align="center">
  <img src="results/magnet/parameters.png" alt="Parameter comparison" width="85%">
  <br>
  <b>Figure 8:</b> Parameter comparison of Dst forecasting models.
</p>

### Sol during a strong storm

Figure 9 follows Sol hour by hour through the strongest storm of the held-out data, which reached a minimum Dst of −387 nT. The storm state rose above the threshold as soon as the southward field turned strongly negative, and the alert stayed on for all 62 storm hours. Across the ten strongest held-out storms, Sol forecast 406 of 435 storm hours (93.3%).

<p align="center">
  <img src="results/magnet/magnet_storm_strongest.png" alt="Sol during the strongest MagNet storm" width="85%">
  <br>
  <b>Figure 9:</b> Hourly Sol forecast during the strongest MagNet storm: (a) solar wind, (b) Dst, (c) storm state, (d) forecast.
</p>

## Case study: the February 2022 Starlink storm

To test how well Sol generalises, it was applied to a storm that is not part of MagNet. On 3 February 2022, SpaceX launched 49 Starlink satellites, and a storm of only minor-to-moderate intensity increased atmospheric drag so much that 38 of them were lost. Hourly solar wind and Dst data from 31 January to 7 February 2022 were taken from NASA's OMNI database. Sol was tuned for a 24-hour horizon on the MagNet training data only, so no value was fitted to the 2022 data.

<p align="center"><b>Table 3:</b> 24-hour forecast of the February 2022 Starlink storm.</p>

<div align="center">

| Metric | 24-hour forecast |
|:---|:---:|
| Accuracy | 0.8214 |
| Precision | 0.2571 |
| Recall | 0.6923 |
| F1 score | 0.3750 |
| Storm hours forecast | 9 of 13 |

</div>

The data contain 13 storm hours in three episodes. Sol forecast 9 of them a full day in advance. Its alerts were already active when the satellites were launched, so it would have warned of the storm conditions they met during their first day in orbit.

<p align="center">
  <img src="results/starlink/starlink_24h.png" alt="Starlink storm, 24-hour forecast" width="85%">
  <br>
  <b>Figure 10:</b> 24-hour forecast of the February 2022 Starlink storm.
</p>

## Data sources

- **MagNet dataset:** hourly Dst index and minute-level solar wind data from NASA's ACE and NOAA's DSCOVR satellites, released for the 2021 MagNet competition. M. Nair et al., "MagNet—A data-science competition to predict disturbance storm-time index (Dst) from solar wind data," *Space Weather*, vol. 21, e2023SW003514, 2023, [doi:10.1029/2023SW003514](https://doi.org/10.1029/2023SW003514).
- **OMNI database:** hourly solar wind and Dst data for 31 January to 7 February 2022, used in the Starlink case study and included in `data/starlink`. J. H. King and N. E. Papitashvili, "Solar wind spatial scales in and comparisons of hourly Wind and ACE plasma and magnetic field data," *J. Geophys. Res. Space Phys.*, vol. 110, A02104, 2005, [doi:10.1029/2004JA010649](https://doi.org/10.1029/2004JA010649).

## Directory structure

```
Sol/
├── data/
│   ├── magnet/                 MagNet CSV files (download them, see below)
│   └── starlink/
│       └── case_study_data.csv OMNI data of the February 2022 storm
├── figures/                    banner and flowchart for this README
├── results/
│   ├── magnet/                 charts and storm figures for MagNet
│   └── starlink/               figure of the 24-hour case study
├── sol/
│   ├── core/
│   │   ├── sol.py              the Sol Algorithm
│   │   ├── data.py             loading, cleaning and splitting the data
│   │   ├── tuning.py           parameter search for Sol
│   │   ├── models.py           the 18 classifiers and the 10-seed runs
│   │   ├── evaluation.py       tables, improvements and Wilcoxon test
│   │   ├── metrics.py          accuracy, precision, recall and F1 score
│   │   ├── plots.py            all charts and figures
│   │   ├── magnet.py           storm figures for MagNet
│   │   └── starlink.py         the 24-hour case study
│   └── main.ipynb              runs everything and prints every result
├── .gitignore
└── README.md
```

## How to reproduce

You only need Python and the MagNet data. The notebook does everything else.

**1. Install Python.** Use Python 3.10 or newer, and install Jupyter with `pip install notebook` (or use VS Code with the Python and Jupyter extensions).

**2. Download the code.**

```
git clone https://github.com/CoffeeIsAllYouNeed/Sol.git && cd Sol
```

**3. Add the MagNet data.** Download the MagNet dataset (see [Data sources](#data-sources)) and copy `labels.csv`, `solar_wind.csv`, `satellite_pos.csv` and `sunspots.csv` into `data/magnet`. Only `labels.csv` and `solar_wind.csv` are required; the other two are used for the correlation heatmap. The Starlink data are already in the repository.

**4. Open the notebook from the `sol` folder.**

```
cd sol && jupyter notebook main.ipynb
```

**5. Run all cells.** In Jupyter choose *Run → Run All Cells*. The first cell updates pip and installs every library, so nothing has to be installed by hand.

**6. Read the results.** The notebook prints every table and draws every figure shown above. It also saves the figures to `results/magnet` and `results/starlink`.

A few notes:

- The full run trains 18 classifiers ten times each, so it can take from several minutes to about an hour. The support vector machines are the slowest part.
- Any hardware works, CPU or GPU. The F1 score, precision, recall and accuracy are fixed by the seeds and will match the tables above, while run times depend on your machine.