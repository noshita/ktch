# ktch - A Python package for model-based morphometrics

[![PyPI version](https://badge.fury.io/py/ktch.svg)](https://pypi.org/project/ktch/) [![Anaconda-Server Badge](https://anaconda.org/conda-forge/ktch/badges/version.svg)](https://anaconda.org/conda-forge/ktch) [![codecov](https://codecov.io/gh/noshita/ktch/branch/main/graph/badge.svg?token=SJN66K7KJY)](https://codecov.io/gh/noshita/ktch) [![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![Python](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

ktch is a Python package for model-based morphometrics with scikit-learn compatible APIs.

## Overview

ktch implements the following morphometric analysis methods:

- Landmark-based methods: Generalized Procrustes Analysis (GPA) with curve/surface semilandmark sliding, thin-plate spline interpolation
- Harmonic-based methods: Elliptic Fourier Analysis (EFA) for 2D/3D closed curves, spherical harmonic analysis (SPHARM) and disk harmonic analysis (DHA) for surfaces
- Theoretical morphological models of coiling: Raup's model and the growing tube model
- File I/O: Support for standard morphometric file formats (TPS, CHC, NEF, SPHARM-PDM, ImageJ ROI)
- Datasets: Built-in example datasets for learning and testing
- Visualization: TPS deformation grids, PCA variance plots (with optional `plot` extra)

All analysis classes follow the scikit-learn API (`fit`, `transform`, `fit_transform`), so you can plug them into your existing pipelines.

## Installation

Python >= 3.11 is required.

### From PyPI

```sh
pip install ktch
```

### From conda-forge

```sh
conda install -c conda-forge ktch
```

### Optional dependencies

Via PyPI:

```sh
pip install ktch[plot]  # matplotlib, plotly, seaborn for visualization
pip install ktch[data]  # pooch for remote dataset downloads
```

Via conda-forge:

```sh
conda install -c conda-forge ktch-plot  # matplotlib, plotly, seaborn for visualization
conda install -c conda-forge ktch-data  # pooch for remote dataset downloads
conda install -c conda-forge ktch-all   # all optional dependencies
```

### Development installation

```sh
git clone https://github.com/noshita/ktch.git
cd ktch
uv sync
```

## Quick start

### Elliptic Fourier Analysis on 2D outlines

```python
from sklearn.decomposition import PCA

from ktch.datasets import load_outline_mosquito_wings
from ktch.harmonic import EllipticFourierAnalysis

# Load outline data (126 specimens, 100 points, 2D)
data = load_outline_mosquito_wings()
coords = data.coords

# Elliptic Fourier Analysis
efa = EllipticFourierAnalysis(n_harmonics=20)
coeffs = efa.fit_transform(coords)

# PCA on EFA coefficients
pca = PCA(n_components=5)
pc_scores = pca.fit_transform(coeffs)
```

## Documentation

See [doc.ktch.dev](https://doc.ktch.dev/stable/) for full documentation:

- Tutorials: Step-by-step guides for GPA, EFA, spherical harmonics, and more
- How-to guides: Task-oriented recipes for data loading, visualization, and pipeline integration
- Explanation: Theoretical background on morphometric methods
- API reference: Complete API documentation

## Contributing and support

Bug reports, feature requests, and usage questions are all welcome via [GitHub Issues](https://github.com/noshita/ktch/issues).

See [CONTRIBUTING.md](https://doc.ktch.dev/dev/CONTRIBUTING/) for development setup and conventions.

## License

ktch is licensed under the [Apache License, Version 2.0](https://github.com/noshita/ktch/blob/main/LICENSE).
