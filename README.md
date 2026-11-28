<p align="center">
  <img src="figures/banner.png" alt="Sol" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/parameters-4-a5b4fc" alt="4 parameters">
  <img src="https://img.shields.io/badge/model%20size-105%20bytes-a5b4fc" alt="105 bytes">
  <img src="https://img.shields.io/badge/hardware-CPU%20only-lightgrey" alt="CPU only">
</p>

# Sol Algorithm

*A lightweight forecasting algorithm that outperforms machine learning classifiers at geomagnetic storm prediction.*

## The problem

A geomagnetic storm (Dst ≤ −50 nT) can damage satellites, power grids and navigation systems. In February 2022, a storm of only moderate strength destroyed 38 of 49 newly launched Starlink satellites. The solar wind is measured at the L1 point, which leaves only 10 to 60 minutes of warning, so a forecast must be both reliable and fast.

Data-driven Dst forecasters keep growing. The winning model of NASA's MagNet competition has about **60 million parameters**, and an ensemble of the top four has **62.69 million**, yet the ensemble lowered the error by only 0.5 nT. These models need GPUs, long tuning and a lot of energy, and every second spent computing is a second taken from the warning time.

## The solution

**Sol** replaces learning with the physics of how a storm builds up. Each hour it estimates the energy the solar wind delivers to the magnetosphere, adds it to a storm state that fades over time, and raises an alert when that state crosses a threshold.

- **4 tunable parameters**, no training stage, and only one stored value between forecasts
- Runs on an ordinary **CPU** in milliseconds, with a stored model of **105 bytes**
- **F1 score 0.6006**, which is **45.7% higher** than the best of 18 tuned machine learning classifiers

## The Sol equation

$$
S(t) = a\,\frac{V B_s}{E_y^{\max}} + b\,\frac{V B_t^{2}\sin^{2}\theta}{\varepsilon'_{\max}} + e^{-1/\tau}\,S(t-1)
$$

A storm alert is issued for the next hour when $S(t) \ge S_{\mathrm{th}}$.

| Symbol | Meaning |
|---|---|
| $V$ | Solar wind speed (km/s) |
| $B_s$ | Southward magnetic field, $-B_z$ when $B_z<0$, otherwise 0 (nT) |
| $B_t$, $\theta$ | Field magnitude (nT) and field angle |
| $E_y^{\max}$, $\varepsilon'_{\max}$ | Scaling constants from the training data |
| $a$, $b$ | Weights of the two energy terms: **0.3609**, **1.7691** |
| $\tau$ | Decay time of the storm state: **17.7493 h** |
| $S_{\mathrm{th}}$ | Alert threshold: **0.6278** |

## How Sol works

<p align="center">
  <img src="figures/flowchart.png" alt="Flowchart of the Sol Algorithm" width="75%">
</p>
<p align="center"><i>Figure 1: Flowchart of the Sol Algorithm.</i></p>

## Results on MagNet

Sol was compared with **18 machine learning classifiers**, each tuned and run over **10 seeds**, on the MagNet dataset (NASA, NOAA and CIRES).

| Metric | Sol | Best classifier |
|---|---|---|
| **F1 score** ↑ | `0.6006` | `0.4123` (Random Forest) |
| **Recall** ↑ | `0.5199` | `0.3863` (Random Forest) |
| **Precision** ↑ | `0.7109` | `0.6673` (Support Vector Machine) |
| **Accuracy** ↑ | `0.9801` | `0.9738` (Histogram Gradient Boosting) |
| **Run time** ↓ | `0.0025 s` | `0.0005 s` (Linear Discriminant Analysis) |
| **Model size** ↓ | `105 B` | `708 B` (Logistic Regression) |

<p align="center">
  <img src="figures/f1_comparison.png" alt="F1 score comparison" width="85%">
</p>
<p align="center"><i>Figure 2: F1 score comparison of Dst forecasting models.</i></p>

During the strongest storm in the held-out data (minimum Dst −387 nT), Sol forecast the first storm hour one hour ahead and kept the alert on for **all 62 storm hours**. Across the ten strongest held-out storms, it caught **406 of 435 storm hours (93.3%)**.

<p align="center">
  <img src="figures/magnet_storm.png" alt="Sol during the strongest MagNet storm" width="85%">
</p>
<p align="center"><i>Figure 3: Hourly Sol forecast during the strongest MagNet storm: (a) solar wind, (b) Dst, (c) storm state, (d) forecast.</i></p>

## Case study: the Starlink storm (February 2022)

Sol was applied to new OMNI data from 31 January to 7 February 2022, which is not part of MagNet. It was tuned for a 24-hour horizon on the MagNet training portion only; no parameter was fitted to the 2022 data.

| Metric | 24-hour forecast |
|---|---|
| **Accuracy** ↑ | `0.8214` |
| **Precision** ↑ | `0.2571` |
| **Recall** ↑ | `0.6923` |
| **F1 score** ↑ | `0.3750` |
| **Storm hours caught** | `9 / 13` |

Sol forecast 9 of the 13 storm hours a day ahead. At the time of the Starlink launch, it was already issuing alerts for the storm conditions of 4 February.

<p align="center">
  <img src="figures/starlink_24h.png" alt="Starlink storm, 24-hour forecast" width="85%">
</p>
<p align="center"><i>Figure 4: 24-hour forecast of the Starlink storm.</i></p>

## Reproduce

Put the MagNet files (`labels.csv`, `solar_wind.csv`, `satellite_pos.csv`, `sunspots.csv`) in `data/magnet`, then run every cell of `sol/main.ipynb`. It installs the libraries, tunes Sol, runs the 18 classifiers over 10 seeds, prints every table and draws every figure. Outputs are saved to `results/`.

```
├── data/
│   ├── magnet/
│   └── starlink/case_study_data.csv
├── figures/
├── results/
│   ├── magnet/
│   └── starlink/
└── sol/
    ├── core/
    └── main.ipynb
```
