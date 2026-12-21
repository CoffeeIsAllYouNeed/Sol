<p align="center"><img src="images/banner.png" alt="Solar wind and geomagnetic storm" width="100%"></p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py&theme=dark" alt="Python" height="30">
  <img src="https://skillicons.dev/icons?i=rust&theme=dark" alt="Rust" height="30">
  <img src="https://skillicons.dev/icons?i=cpp&theme=dark" alt="C++" height="30">
  <img src="https://skillicons.dev/icons?i=c&theme=dark" alt="C" height="30">
  <img src="https://skillicons.dev/icons?i=r&theme=dark" alt="R" height="30">
  <img src="images/ada.svg" alt="Ada" height="30">
</p>

## Problem

- The compute needed to forecast the Dst index has been growing every decade, and so has the cost per forecast.
- NOAA's operational Dst forecast comes from its Geospace model, which runs on a supercomputer; NOAA's weather supercomputers were contracted for 505 million US dollars.
- State-of-the-art deep learning models need between 72,348 and 3,785,531,938 FLOPs per forecast, and still miss more than half of all storm hours.

## Root cause

- Storm forecasting is approached as an AI problem: more parameters, more input features (the third-ranked MagNet model alone used 186 features).

## Solution

- Approach: Geophysics problem. Not an AI problem.
- Storms are driven by the solar wind speed, the southward interplanetary magnetic field (IMF), the IMF latitude angle and the disturbance already present in the magnetosphere.

<details>
<summary><b>Figure 2: Pearson correlation of the solar wind parameters with Dst</b></summary>
<p align="center"><img src="images/corr.png" alt="Pearson correlation with Dst" width="70%"></p>
</details>

- Combined these quantities into the Sol Algorithm, a 4-parameter algorithm that needs 19 FLOPs per forecast:

```math
\Large D(t) = i_1 \left( \frac{V^{2} \, B_s}{s_1^{\max}} \right) + i_2 \left( \frac{V^{4} \, B^{2} \, \sin^{2}\theta_{\mathrm{lat}}}{s_2^{\max}} \right) + e^{\left(\dfrac{-1}{\tau}\right)} \, D(t-1)
```

```math
\Large B_s = \begin{cases} -B_z, & B_z < 0 \\ 0, & B_z \ge 0 \end{cases} \qquad \hat{y}(t+N) = \mathbb{1}\left[D(t) \ge D_{\mathrm{th}}\right]
```

| Symbol | Meaning |
|:---|:---|
| $D(t)$ | Disturbance magnitude of the magnetosphere at hour $t$ |
| $V$ | Solar wind bulk speed (km/s) |
| $B_s$ | Southward IMF component (nT) |
| $B$ | IMF magnitude (nT) |
| $\theta_{\mathrm{lat}}$ | IMF latitude angle (GSM) |
| $i_1, i_2$ | Coupling coefficients |
| $s_1^{\max}, s_2^{\max}$ | Normalization factors (maximum of each term on the tuning data) |
| $\tau$ | Ring current decay time (h) |
| $D_{\mathrm{th}}$ | Storm threshold |
| $N$ | Forecast horizon (h) |

- Tuning: Optuna, 1000 trials, seed 42, per period, in steps of 0.01: $i_1, i_2 \in [-1, 1]$, $\tau \in [15, 20]$ h, $D_{\mathrm{th}} \in [0, 20]$, tuned only on the validation hours with Dst > −50 nT
- Storm label: Dst ≤ −30 nT

## Results

- Compared with five state-of-the-art models (TriQXNet and the first to fourth ranked models of the [MagNet competition](https://github.com/drivendataorg/magnet-geomagnetic-field)), all retrained on the same data split as Sol.
- Private data, mean ± standard deviation over the 9 public–private pairs:

<div align="center">

| Model | Recall | F2 score | FLOPs per forecast |
|:---|:---:|:---:|---:|
| TriQXNet | 0.414 ± 0.22 | 0.426 ± 0.20 | 24,302,013 |
| Ali | 0.474 ± 0.20 | 0.482 ± 0.17 | 3,785,531,938 |
| Trotta | 0.470 ± 0.29 | 0.427 ± 0.22 | 33,463,505 |
| Medina and Medina | 0.426 ± 0.23 | 0.418 ± 0.23 | 72,348 |
| Eissa and Amer | 0.410 ± 0.22 | 0.412 ± 0.19 | 2,236,652,607 |
| **Sol Algorithm** | **0.795 ± 0.11** | **0.659 ± 0.09** | **19** |

</div>

- Sol: 67.7% higher recall and 36.8% higher F2 score than the best of them, with about 3,800 times less compute than the lowest-compute of them.
- Recall by Dst range: 0.755 ± 0.11 for −50 < Dst ≤ −30 nT, and between 0.962 and 1.000 for all lower Dst ranges.

<details open>
<summary><b>Figure 4: Benchmark comparison: (a) recall, (b) F2 score, (c) FLOPs per forecast</b></summary>
<p align="center"><img src="images/bench_combined.png" alt="Benchmark comparison" width="70%"></p>
</details>

- Languages: identical forecasts in all six languages; run time for a private period, mean ± standard deviation:

<div align="center">

| Language | Run time (ms) | Size (bytes) |
|:---|:---:|---:|
| C | **0.371 ± 0.21** | **48** |
| Rust | 1.136 ± 0.42 | **48** |
| Ada | 1.294 ± 0.58 | **48** |
| C++ | 1.311 ± 0.62 | **48** |
| Python | 2.601 ± 0.82 | 143 |
| R | 3.208 ± 1.17 | 872 |

</div>

- Tuned parameters:

<div align="center">

| Parameter | train_a | train_b | train_c | Starlink |
|:---|:---:|:---:|:---:|:---:|
| τ | 19.58 | 15.01 | 18.26 | 18.80 |
| i₁ | 0.03 | 0.91 | 0.13 | −0.41 |
| i₂ | 0.87 | 0.07 | 0.79 | 0.86 |
| D<sub>th</sub> | 0.02 | 0.34 | 0.04 | 0.41 |
| s₁<sup>max</sup> | 2.03 × 10⁷ | 1.32 × 10⁷ | 2.26 × 10⁷ | 4.35 × 10⁶ |
| s₂<sup>max</sup> | 4.14 × 10¹⁴ | 1.88 × 10¹⁴ | 6.14 × 10¹⁴ | 1.93 × 10¹³ |

</div>

- Starlink case study: the G1 (minor) storm that deorbited 38 of the 49 Starlink satellites launched on 3 February 2022 was forecast 24 hours in advance: 29 of 30 storm hours, recall 0.967, F2 score 0.901, 12 false alarms.

<details open>
<summary><b>Figure 5: Sol forecast of the February 2022 storm, 24 h ahead: (a) Dst, (b) D(t), (c) forecast and outcome</b></summary>
<p align="center"><img src="images/case24_wide.png" alt="February 2022 storm forecast" width="100%"></p>
</details>

<details>
<summary><b>Figure A.1: Dst distribution</b></summary>
<p align="center"><img src="images/dst_dist.png" alt="Dst distribution" width="70%"></p>
</details>

<details>
<summary><b>Figure A.2: Sol confusion matrix, summed over the nine public–private pairs</b></summary>
<p align="center"><img src="images/fig_confusion.png" alt="Confusion matrix" width="70%"></p>
</details>

<details>
<summary><b>Figure A.3: Sol recall by Dst range</b></summary>
<p align="center"><img src="images/recall_intensity.png" alt="Sol recall by Dst range" width="70%"></p>
</details>

<details>
<summary><b>Figure A.4: Sol recall and F2 score by forecast horizon</b></summary>
<p align="center"><img src="images/fig_lead_time.png" alt="Sol recall and F2 score by forecast horizon" width="70%"></p>
</details>

## How to Run

**Step 1: Setup**

```bash
git clone https://github.com/CoffeeIsAllYouNeed/Sol.git
cd Sol
pip install -r requirements.txt
Rscript -e "install.packages('IRkernel', repos = 'https://cloud.r-project.org'); IRkernel::installspec()"
```

- EDA runs in R: install [R](https://cran.r-project.org) first
- Optional, for the language results: Rust (rustc), C and C++ (gcc and g++ 16.2.0), Ada (GNAT 15.3.0); the notebook finds and builds them automatically and skips any that are missing

**Step 2: Add data**

- Download [dataset](https://zenodo.org/record/8197443)
- Add public 'solar_wind.csv' and 'dst_labels.csv' to 'data/magnet/public'
- Add private 'solar_wind.csv' and 'dst_labels.csv' to 'data/magnet/private'
- For the Starlink case study, add hourly [OMNI](https://omniweb.gsfc.nasa.gov/form/dx1.html) data from 31 Jan to 7 Feb 2022 as 'data/starlink/case_study_data.csv'

**Step 3: Run**

- Run 'EDA.ipynb' (R kernel): missing values, Pearson correlation with Dst, Dst distribution
- Run 'prediction.ipynb': Sol on MagNet public and private data, languages, forecast horizon, confusion matrix, FLOPs per forecast (counted with PyTorch), Starlink case study

## Live predictions

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 21 Nov 2026
- **Hardware:** Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz)

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Python size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.98 | -0.39 | 19.83 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.05 | 1.07 | 1.37 | 143 | Yes | ✅ |
| 08 Nov 2026 | 0.87 | -0.14 | 15.00 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.24 | 0.21 | 1.46 | 143 | No | ❌ |
| 15 Nov 2026 | 0.90 | -0.89 | 18.77 | 2.99 × 10⁶ | 1.04 × 10¹³ | 0.17 | 0.22 | 0.69 | 143 | Yes | ❌ |

</div>
