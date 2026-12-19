# PCR vs PLS regression — *Communities and Crime* data

Project for the course *Automatic Model Selection Methods* (AMSE): present Partial Least Squares (PLS) regression and
explain how it differs from Principal Components Regression (PCR), on a real data set with many correlated predictors.

Both methods replace the 100 predictors by a few components and regress the response on them:
**PCR builds its components from the predictors only** (maximum variance), **PLS also uses the response**
(maximum covariance with *y*). Both are coded by hand (SVD for PCR, PLS1 algorithm of the slides of G. Sanchez);
scikit-learn is only used to check the results.

The methods and the results are explained in the report, [`rapport_PLS_vs_PCR.pdf`](rapport_PLS_vs_PCR.pdf);
the notebook contains the code, and `extra_analyses.py` reproduces the additional numbers of the revised report.

## Contents

| File | Description |
|---|---|
| `rapport_PLS_vs_PCR.pdf` | The report (5 pages + references): the methods, the protocol, the results and the comparison of PCR, PLS and OLS, with ridge and lasso as benchmarks |
| `02_pcr_vs_pls_communities_crime_EN.ipynb` | The notebook: data cleaning, PCA, PCR and PLS for every number of components, choice of *k* by cross-validation, comparison with OLS on a test sample, coefficients |
| `extra_analyses.py` | Additional numbers of the report: best single predictor vs first PLS component, the principal components most related to crime (why PCR needs 8 components), ridge and lasso benchmarks |
| `report/` | LaTeX source of the report (`report.tex`) and its figures |
| `datas/communities.data` | The data (UCI *Communities and Crime*) |
| `datas/communities.names` | Description of the data set and column names |
| `pyproject.toml`, `uv.lock` | Python dependencies |

## Data

*Communities and Crime* (UCI Machine Learning Repository; Redmond & Baveja, 2002; CC BY 4.0): 1,994 US communities in
46 states, 1990 census and 1995 FBI statistics. Response: violent crimes per inhabitant. After cleaning, 100
socio-economic predictors.

## Method in short

- Train/test split **by state** (36 states for training, 10 for the test).
- Number of components *k* chosen by 5-fold cross-validation **by state** on the training sample.
- OLS, PCR and PLS compared on the test states; ridge and lasso (penalty chosen by the same cross-validation) as benchmarks.

| Model | *k* | Test MSE | Test R² |
|---|---|---|---|
| OLS | 100 | 0.0217 | 0.59 |
| PCR | 8 | 0.0194 | 0.63 |
| PLS | 4 | 0.0179 | 0.66 |
| Ridge | — | 0.0182 | 0.65 |
| Lasso | — | 0.0182 | 0.65 |

PLS reaches the same accuracy as PCR with half as many components; both give more stable coefficients than OLS
(4 sign reversals each, against 15 for OLS and 12 for ridge). These results rest on a single split of 10 states.

## How to run

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/mathiasprat68-pixel/automatic-model-selection.git
cd automatic-model-selection
uv sync
```

Then open `02_pcr_vs_pls_communities_crime_EN.ipynb` with the `.venv` kernel (VS Code or Jupyter) and run all cells
from the root of the repository. The additional analyses run from the root as well:

```bash
uv run python extra_analyses.py
```

To rebuild the report from its source: `cd report && xelatex report.tex` (needs the TeX Gyre Termes font).

## Authors

Milan Goossens, Mathias Prat, Evans Tiouira Arcadias

## References

- G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, Sections 6.2 and 6.3.
- G. Sanchez, *Partial Least Squares Regression*, slides.
- S. Hué, *Automatic Model Selection Methods*, AMSE.
