# OMNI hindcast

- **Data source:** [NASA OMNIWeb](https://omniweb.gsfc.nasa.gov/form/dx1.html)
- **Latest data available:** 21 Nov 2026
- **Hardware:** Intel Core i5-13450HX CPU (10 cores, 16 threads, 2.4 GHz)
- **Storm day:** a day is a storm day if Sol gives an alert in at least one hour

<div align="center">

| Date | i₁ | i₂ | τ<br>(h) | s₁<sup>max</sup> | s₂<sup>max</sup> | D<sub>th</sub> | D(t) | Time<br>(ms) | Python size<br>(bytes) | Sol:<br>storm? | Correct? |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 01 Nov 2026 | 0.98 | -0.39 | 19.83 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.05 | 1.07 | 1.37 | 143 | Yes | ✅ |
| 08 Nov 2026 | 0.87 | -0.14 | 15.00 | 1.04 × 10⁷ | 1.23 × 10¹⁴ | 0.24 | 0.21 | 1.46 | 143 | No | ❌ |

</div>

## Add a day

```
cd src && python -m research.hindcast.hindcast_runner ..\data\omni\omni2_2026.lst 2026-11-15
```
