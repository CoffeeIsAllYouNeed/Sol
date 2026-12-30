<p align="center">
     <img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache_2.0-3DF57A?logo=apache&logoColor=white&labelColor=040316">
     <img alt="Python 3.10 | 3.11 | 3.12" src="https://img.shields.io/badge/python-3.10_|_3.11_|_3.12-3DABF5?logo=python&logoColor=white&labelColor=040316">
     <a href="https://pypi.org/project/sol-algorithm/">
         <img alt="PyPI" src="https://img.shields.io/pypi/v/sol-algorithm?logo=pypi&logoColor=white&labelColor=040316&color=F5D33D">
     </a>
     <a href="https://github.com/CoffeeIsAllYouNeed/Sol/actions/workflows/tests.yml">
         <img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/CoffeeIsAllYouNeed/Sol/tests.yml?label=tests&logo=githubactions&logoColor=white&labelColor=040316">
     </a>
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
python-package/         Sol Python package
src/research/
├── utils/              shared loading, splitting, scoring and plotting
├── magnet/             Sol and the 5 benchmark models on the MagNet data
├── starlink/           February 2022 Starlink case study
└── hindcast/           daily OMNI hindcasts
notebooks/              EDA and prediction notebooks
tests/                  pytest tests
demo/                   sample data and data guide
```

## Reproduce the research

- Setup: `pip install -r requirements.txt`
- Data: see [demo/README.md](demo/README.md)
- Run: `notebooks/EDA.ipynb`, then `notebooks/prediction.ipynb`

## Use the Sol package

- Install: `pip install "sol-algorithm[tuning] @ git+https://github.com/CoffeeIsAllYouNeed/Sol#subdirectory=python-package"`
- Use:

```python
from sol import Sol

model = Sol(horizon=24).fit(X, y)
storms = model.predict(X_new)
```

## OMNI hindcast

- Daily hindcasts on recent OMNI data: [HINDCAST.md](HINDCAST.md)
