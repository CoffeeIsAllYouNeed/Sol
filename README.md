<p align="center"><img src="images/banner.png" alt="Solar wind and geomagnetic storm" width="100%"></p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,rust,cpp,r&theme=dark" alt="Python, Rust, C++, R" height="40">
</p>

## Problem

- Architectures to predict geomagnetic storms are computationally heavy. (NASA-IBM Surya: 1.46 GB fp32, 128× A100 80GB)

## Root cause

- High count: Parameters & Data features. (NASA-IBM Surya: 366M params, 257 TB solar data)

## Solution

- Approach: Heliophysics problem. Not an AI problem.
- Geomagnetic storm intensity depends on correlating factors: solar wind speed, southward magnetic field and field angle, and present disturbance in magnetosphere.
- Combined these factors into ‘Sol’ Algorithm (4 params, size: 143 bytes) below:

```math
\Large D(t) = i_1 \left( \frac{V^{2} \, B_s}{s_1^{\max}} \right) + i_2 \left( \frac{V^{4} \, B_t^{2} \, \sin^{2}\theta}{s_2^{\max}} \right) + e^{\left(\dfrac{-1}{\tau}\right)} \, D(t-1)
```

```math
\Large \text{Forecast}(t+N) = \begin{cases} \text{Storm} & \text{if } D(t) \ge D_{\mathrm{th}} \\ \text{No storm} & \text{otherwise} \end{cases}
```

## Result

- Compared with 18 machine learning classifiers on the MagNet dataset (mean ± std over train A, B, C and 10 seeds).

<div align="center">

| Metric | Sol | Best classifier |
|:---|:---:|:---:|
| Recall | **0.7957** (+187.8%) | 0.2765 (Quadratic Discriminant Analysis) |
| F2 score | **0.6668** (+142.8%) | 0.2746 (Quadratic Discriminant Analysis) |
| Run time | 0.0053 s | – |
| Memory | **143 bytes** (81.0% less) | 754 bytes (Logistic Regression) |

</div>

<details open>
<summary><b>Figure 1: Recall</b></summary>
<p align="center"><img src="images/recall.png" alt="Recall" width="85%"></p>
</details>

<details>
<summary><b>Figure 2: F2 score</b></summary>
<p align="center"><img src="images/F2.png" alt="F2 score" width="85%"></p>
</details>

<details>
<summary><b>Figure 3: Run time</b></summary>
<p align="center"><img src="images/runtime.png" alt="Run time" width="85%"></p>
</details>

<details>
<summary><b>Figure 4: Memory requirement</b></summary>
<p align="center"><img src="images/memory.png" alt="Memory requirement" width="85%"></p>
</details>

<details>
<summary><b>Figure 5: Run time and memory by language</b></summary>
<p align="center"><img src="images/language_runtime.png" alt="Run time by language" width="85%"></p>
<p align="center"><img src="images/language_memory.png" alt="Memory by language" width="85%"></p>
</details>

## How to Run

**Step 1: Setup**

```bash
git clone https://github.com/CoffeeIsAllYouNeed/Sol.git
cd Sol
pip install -r requirements.txt
Rscript -e "install.packages(c('IRkernel', 'ggplot2', 'ggcorrplot'), repos = 'https://cloud.r-project.org'); IRkernel::installspec()"
```

- EDA runs in R: install [R](https://cran.r-project.org) first

**Step 2: Add data**

- Download [dataset](https://www.kaggle.com/datasets/arashnic/soalr-wind)
- Add 'labels.csv' and 'solar_wind.csv' to 'data/magnet'

**Step 3: Run**

- Run 'eda_r.ipynb' (R kernel)
- Run 'prediction.ipynb'
- Saved results in 'Sol/results' are reused, so no rerun is needed. Set `RERUN = True` to run again.

## Live predictions

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 12 Nov 2026
- **Hardware:** Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz)

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.65 | -0.79 | 16.86 | 6.69e+05 | 5.91e+11 | 0.63 | 0.80 | 0.28 | 134 | Yes | ✅ |
| 07 Nov 2026 | 0.14 | -0.96 | 17.93 | 5.54e+05 | 3.26e+11 | -0.08 | -0.13 | 0.22 | 134 | No | ✅ |
| 08 Nov 2026 | 0.14 | -0.96 | 17.93 | 5.43e+05 | 1.02e+12 | -0.03 | 0.00 | 0.22 | 134 | Yes | ✅* |

</div>

<p align="center"><sub>* 08 Nov 2026: minimum Dst −38 nT, close to the −50 nT storm threshold; counted as a storm.</sub></p>