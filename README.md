<p align="center"><img src="images/banner.png" alt="Solar wind and geomagnetic storm" width="100%"></p>

<p align="center">
  <img src="https://skillicons.dev/icons?i=py,rust,cpp,c,r&theme=dark" alt="Python, Rust, C++, C, R" height="40">
  <img src="https://img.shields.io/badge/Ada-02f88c?style=for-the-badge&logo=ada&logoColor=white" alt="Ada" height="40">
</p>

## Problem

- Architectures to predict geomagnetic storms are computationally heavy. (NASA-IBM Surya: 1.46 GB fp32, 128× A100 80GB)

## Root cause

- High count: Parameters & Data features. (NASA-IBM Surya: 366M params, 257 TB solar data)

## Solution

- Approach: Geophysics problem. Not an AI problem.
- Geomagnetic storm intensity depends on correlating factors: solar wind speed, southward magnetic field and field angle, and present disturbance in magnetosphere.
- Combined these factors into ‘Sol’ Algorithm (4 params, 17 FLOPs per forecast, size: 143 bytes) below:

```math
\Large D(t) = i_1 \left( \frac{V^{2} \, B_s}{s_1^{\max}} \right) + i_2 \left( \frac{V^{4} \, B_t^{2} \, \sin^{2}\theta}{s_2^{\max}} \right) + e^{\left(\dfrac{-1}{\tau}\right)} \, D(t-1)
```

```math
\Large \text{Forecast}(t+N) = \begin{cases} \text{Storm} & \text{if } D(t) \ge D_{\mathrm{th}} \\ \text{No storm} & \text{otherwise} \end{cases}
```

## Results

- Private data: Sol F2 score 0.6341 and recall 0.7077, 57.4% and 68.2% higher than the best of 18 classifiers.
- Starlink case study: 29 of 30 storm hours forecast 24 hours in advance.

<details open>
<summary><b>Figure 1: Recall</b></summary>
<p align="center"><img src="images/recall_col.png" alt="Recall" width="85%"></p>
</details>

<details>
<summary><b>Figure 2: F2 score</b></summary>
<p align="center"><img src="images/F2_col.png" alt="F2 score" width="85%"></p>
</details>

<details>
<summary><b>Figure 3: Run time</b></summary>
<p align="center"><img src="images/runtime_col.png" alt="Run time" width="85%"></p>
</details>

<details>
<summary><b>Figure 4: Model size</b></summary>
<p align="center"><img src="images/size_col.png" alt="Model size" width="85%"></p>
</details>

<details>
<summary><b>Figure 5: Run time and model size by language</b></summary>
<p align="center"><img src="images/languages_col.png" alt="Run time and model size by language" width="85%"></p>
<p align="center"><img src="images/languages_size_col.png" alt="Run time and model size by language" width="85%"></p>
</details>

<details>
<summary><b>Figure 6: Storm example</b></summary>
<p align="center"><img src="images/fig_storm_N1.png" alt="Storm example" width="85%"></p>
</details>

<details>
<summary><b>Figure 7: Confusion matrix</b></summary>
<p align="center"><img src="images/fig_confusion.png" alt="Confusion matrix" width="85%"></p>
</details>

<details>
<summary><b>Figure 8: ROC curves</b></summary>
<p align="center"><img src="images/fig_roc.png" alt="ROC curves" width="85%"></p>
</details>

<details>
<summary><b>Figure 9: Scores by forecast horizon</b></summary>
<p align="center"><img src="images/fig_lead_time.png" alt="Scores by forecast horizon" width="85%"></p>
</details>

<details>
<summary><b>Figure 10: February 2022 storm and Starlink deorbit</b></summary>
<p align="center"><img src="images/case24_col.png" alt="February 2022 storm and Starlink deorbit" width="85%"></p>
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

**Step 2: Add data**

- Download [dataset](https://zenodo.org/record/8197443)
- Add public 'solar_wind.csv' and 'dst_labels.csv' to 'data/magnet/public'
- Add private 'solar_wind.csv' and 'dst_labels.csv' to 'data/magnet/private'

**Step 3: Run**

- Run 'EDA.ipynb' (R kernel)
- Run 'prediction.ipynb'

## Live predictions

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 12 Nov 2026
- **Hardware:** Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz)

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.65 | -0.79 | 16.86 | 6.69 × 10⁵ | 5.91 × 10¹¹ | 0.63 | 0.80 | 0.28 | 134 | Yes | ✅ |
| 08 Nov 2026 | 0.14 | -0.96 | 17.93 | 5.43 × 10⁵ | 1.02 × 10¹² | -0.03 | 0.00 | 0.22 | 134 | Yes | ✅ |

</div>