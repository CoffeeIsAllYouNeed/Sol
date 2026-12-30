<p align="center">
     <img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache_2.0-3DF57A?logo=apache&logoColor=white&labelColor=040316">
     <img alt="Python 3.11" src="https://img.shields.io/badge/python-3.11-3DABF5?logo=python&logoColor=white&labelColor=040316">
     <a href="https://arxiv.org">
         <img alt="arXiv" src="https://img.shields.io/badge/arXiv-paper-F53D3D?logo=arxiv&logoColor=white&labelColor=040316">
     </a>
</p>

## Sol algorithm

Sol algorithm can forecast geomagnetic storms WITH: 

- high accuracy.
- long time window (optimal performance upto 12+ hours).
- low compute (doesn't need a GPU).

## Structure

```
src/
├── sol/                Sol forecaster, tuner and hourly re-tuner
└── research/
    ├── utils/          shared loading, splitting, scoring and plotting
    ├── magnet/         Sol and the 5 benchmark models on the MagNet data
    └── starlink/       February 2022 Starlink case study on OMNI data
notebooks/
├── EDA.ipynb           data analysis figures
└── prediction.ipynb    results, tables and figures
```

## Usage

Put the MagNet data in `data/magnet/public` and `data/magnet/private`, and the OMNI file in `data/omni`, then run `notebooks/EDA.ipynb` and `notebooks/prediction.ipynb`.
