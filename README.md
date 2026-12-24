<p align="center"><img src="images/banner.png" alt="Solar wind and geomagnetic storm" width="100%"></p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py&theme=dark" alt="Python" height="35">
  <img src="https://skillicons.dev/icons?i=rust&theme=dark" alt="Rust" height="35">
  <img src="https://skillicons.dev/icons?i=cpp&theme=dark" alt="C++" height="35">
  <img src="https://skillicons.dev/icons?i=c&theme=dark" alt="C" height="35">
  <img src="https://skillicons.dev/icons?i=r&theme=dark" alt="R" height="35">
  <img src="images/ada.svg" alt="Ada" height="35">
</p>

## Problem

- Geomagnetic storms can severely damage satellites, navigation systems, and power grids; on 4 February 2022, a G1 (minor) storm caused 38 of the 49 Starlink satellites launched a day earlier to deorbit.
- State-of-the-art Dst models need up to 3,785,531,938 FLOPs per forecast, yet forecast storms only a few hours ahead.

## Solution

- **Sol Algorithm:** a 4-parameter algorithm comprised of two solar wind–magnetosphere coupling terms, a decay term for the disturbance already present in the magnetosphere, and a storm threshold.
- **Inputs:** solar wind speed, IMF magnitude, north–south IMF component and IMF latitude angle.
- **Performance:** 67.7% higher recall and 36.8% higher F2 score than the best of five state-of-the-art models, with 19 FLOPs per forecast, about 3,800 times less compute than the lowest-compute of them.

<details>
<summary><b>Figure 2: Pearson correlation of the solar wind parameters with Dst</b></summary>
<p align="center"><img src="images/corr.png" alt="Pearson correlation of the solar wind parameters with Dst" width="60%"></p>
</details>

```math
D(t)=i_1\frac{V^2 B_s}{s_1^{\max}}+i_2\frac{V^4 B^2\sin^2\theta_{\mathrm{lat}}}{s_2^{\max}}+e^{-1/\tau}D(t-1)
```

where:<br>
$D(t)$&emsp;disturbance magnitude at hour $t$;<br>
$V$&emsp;solar wind bulk speed (km/s);<br>
$B_s$&emsp;southward IMF component (nT);<br>
$B$&emsp;IMF magnitude (nT);<br>
$\theta_{\mathrm{lat}}$&emsp;IMF latitude angle (GSM);<br>
$s_1^{\max}, s_2^{\max}$&emsp;normalization factors;<br>
$i_1, i_2$&emsp;coupling coefficients;<br>
$\tau$&emsp;ring current decay time (h).

The southward IMF component is

```math
B_s=\begin{cases}-B_z, & B_z<0\\ 0, & \text{otherwise}\end{cases}
```

where $B_z$ is the north–south IMF component in GSM coordinates (nT). The forecast of Sol for hour $t+N$ is

```math
\hat{y}(t+N)=\mathbb{1}\left[D(t)\ge D_{\mathrm{th}}\right]
```

where:<br>
$\hat{y}(t+N)$&emsp;forecast: 1 = storm, 0 = no storm;<br>
$D_{\mathrm{th}}$&emsp;storm threshold.

## Results

<details>
<summary><b>Table 4: Benchmark results on the private data</b></summary>
<p align="center"><img src="images/table_bench.png" alt="Benchmark results on the private data" width="80%"></p>
</details>
<details>
<summary><b>Figure 4(a): Recall</b></summary>
<p align="center"><img src="images/bench_recall.png" alt="Recall" width="45%"></p>
</details>
<details>
<summary><b>Figure 4(b): F2 score</b></summary>
<p align="center"><img src="images/bench_f2.png" alt="F2 score" width="45%"></p>
</details>
<details>
<summary><b>Figure 4(c): FLOPs per forecast</b></summary>
<p align="center"><img src="images/bench_flops.png" alt="FLOPs per forecast" width="45%"></p>
</details>
<details>
<summary><b>Table 5: Run time and size of Sol by programming language</b></summary>
<p align="center"><img src="images/table_languages.png" alt="Run time and size of Sol by programming language" width="45%"></p>
</details>
<details>
<summary><b>Table 2: Tuned Sol parameters</b></summary>
<p align="center"><img src="images/table_params.png" alt="Tuned Sol parameters" width="45%"></p>
</details>
<details>
<summary><b>Figure 5: Sol forecast of the February 2022 storm, 24 h ahead: (a) Dst, (b) D(t), (c) forecast and outcome</b></summary>
<p align="center"><img src="images/case24_wide.png" alt="Sol forecast of the February 2022 storm, 24 h ahead: (a) Dst, (b) D(t), (c) forecast and outcome" width="90%"></p>
</details>
<details>
<summary><b>Figure A.2: Sol confusion matrix, summed over the nine public–private pairs</b></summary>
<p align="center"><img src="images/fig_confusion.png" alt="Sol confusion matrix, summed over the nine public–private pairs" width="45%"></p>
</details>
<details>
<summary><b>Figure A.3: Sol recall by Dst range</b></summary>
<p align="center"><img src="images/recall_intensity.png" alt="Sol recall by Dst range" width="45%"></p>
</details>
<details>
<summary><b>Figure A.4: Sol recall and F2 score by forecast horizon</b></summary>
<p align="center"><img src="images/fig_lead_time.png" alt="Sol recall and F2 score by forecast horizon" width="45%"></p>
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

- Run 'EDA.ipynb'
- Run 'prediction.ipynb'

## Live predictions

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 21 Nov 2026
- **Hardware:** Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz)

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Python size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.98 | -0.39 | 19.83 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.05 | 1.07 | 1.37 | 143 | Yes | ✅ |
| 08 Nov 2026 | 0.87 | -0.14 | 15.00 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.24 | 0.21 | 1.46 | 143 | No | ❌ |

</div>

## Hourly re-tuning and Starlink case study

`scripts/sol_hourly_retune.py` reproduces the main MagNet results of the paper: initial parameters from Optuna (TPE, 1000 trials, seeds 40, 41 and 42), then tau, i1 and i2 re-tuned every hour by exhaustive grid search on a GPU over the past 720 labelled hours, and D_th re-tuned by exact search from 0 to 20 in steps of 0.01. Run it from the repository root with the MagNet data in `data/magnet/public` and `data/magnet/private`.

`scripts/sol_starlink_case.py` reproduces the February 2022 Starlink case study and Figure 5, using the hourly OMNI file in `data/omni` (1 February 2021 to 8 February 2022).

Both scripts need PyTorch with CUDA, Optuna, NumPy, pandas, SciPy and Matplotlib.

The weekly hindcasts in this repository use the original tuning, in which the parameters are tuned once per period, not the hourly re-tuning used for the results in the paper.
