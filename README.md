<p align="center"><img src="images/banner.png" alt="Solar wind and geomagnetic storm" width="100%"></p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,rust,cpp,r&theme=dark" alt="Python, Rust, C++, R" height="40">
</p>

## Problem

- Neural networks used to forecast geomagnetic storm require high compute. (NASA-IBM Surya: 1.46 GB fp32, 128× A100 80GB)

## Root cause

- High parameter count & Large volume of data. (NASA-IBM Surya: 366M params, 257 TB solar data)

## Solution

- It is a Heliophysics problem. Not AI problem.  
- Disturbance intensity of geomagnetic storm depends on: solar wind speed, southward magnetic field, field angle and present disturbance in magnetosphere.
- We combined these factors to form ‘Sol’ Algorithm (4 params, size: 143 bytes):

```math
\Large D(t) = i_1 \left( \frac{V^{2} \, B_s}{s_1^{\max}} \right) + i_2 \left( \frac{V^{4} \, B_t^{2} \, \sin^{2}\theta}{s_2^{\max}} \right) + e^{\left(\dfrac{-1}{\tau}\right)} \, D(t-1)
```

```math
\Large \text{Forecast}(t+N) = \begin{cases} \text{Storm} & \text{if } D(t) \ge D_{\mathrm{th}} \\ \text{No storm} & \text{otherwise} \end{cases}
```

## Results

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

## How to Reproduce Repo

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

- Run 'EDA.ipynb' 
- Run 'prediction.ipynb'


## How to use Sol

- [Sol/code/core/sol_code](https://github.com/CoffeeIsAllYouNeed/Sol/tree/main/Sol/code/core/sol_code) contains code for Sol algorithm. (Python, R, Rust, C++)

## Live predictions

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 12 Nov 2026

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.65 | -0.79 | 16.86 | 6.69 × 10⁵ | 5.91 × 10¹¹ | 0.63 | 0.80 | 0.28 | 134 | Yes | ✅ |
| 08 Nov 2026 | 0.14 | -0.96 | 17.93 | 5.43 × 10⁵ | 1.02 × 10¹² | -0.03 | 0.00 | 0.22 | 134 | Yes | ✅ |

</div>
