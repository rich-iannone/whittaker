<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/hero.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/hero.light.svg" width="100%" alt="The Whittaker wordmark drawing itself in over two streams of noisy points, each smoothed by a curve that swings from wiggly to flat and settles on the smoothness GCV picks. Below it: 'Generalized additive models for Python, with the depth of R's mgcv', then 18 smooth bases, 18 response families, GCV, REML and ML, and VI and NUTS sampling, then pip install whittaker.">
  </picture>
</p>

<p align="center">
<a href="https://pypi.org/project/whittaker/"><img src="https://img.shields.io/pypi/v/whittaker?logo=python&logoColor=white&color=orange" alt="PyPI"></a>
<a href="https://pypi.org/project/whittaker/"><img src="https://img.shields.io/pypi/pyversions/whittaker.svg" alt="Python versions"></a>
<a href="https://pypistats.org/packages/whittaker"><img src="https://img.shields.io/pypi/dm/whittaker" alt="Downloads"></a>
<a href="https://choosealicense.com/licenses/mit/"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
<a href="https://github.com/rich-iannone/whittaker/actions/workflows/ci.yml"><img src="https://github.com/rich-iannone/whittaker/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

<p align="center">
  <a href="https://rich-iannone.github.io/whittaker/"><strong>Documentation</strong></a> ·
  <a href="https://rich-iannone.github.io/whittaker/user-guide/get-started.html">User Guide</a> ·
  <a href="https://rich-iannone.github.io/whittaker/reference/">API Reference</a> ·
  <a href="https://rich-iannone.github.io/whittaker/cookbook/">Cookbook</a>
</p>

**Whittaker** fits generalized additive models in Python: regressions in which each effect is a smooth curve learned from the data, with **its smoothness chosen automatically**. It brings the depth of R's [mgcv](https://cran.r-project.org/package=mgcv) to Pandas, Polars, and any Narwhals DataFrame, with an interactive chart for every fit.

You write a model the way you would in mgcv, as a formula of smooth terms. Whittaker picks how wiggly each curve should be, and gives you the standard errors, tests and diagnostics to trust it.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/model.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/model.light.svg" width="100%" alt="Fitting co2 ~ s(t) + s(month, bs='cc', k=12) to monthly CO2 values from 1958 to 1999. The data draws in, then the smooth trend, then the seasonal cycle on top of it, with a close-up of three years. On the right, each term's partial effect with its band and its effective degrees of freedom: 1.77 for the trend and 8.02 for the season.">
  </picture>
</p>

## Installation

```bash
pip install whittaker
```

Whittaker needs Python 3.10 or later. Its core depends only on NumPy, SciPy and Narwhals. Extras add the DataFrame libraries and charts you want to use.

```bash
pip install "whittaker[pd,altair]"   # Pandas, and Altair charts for plot() and check()
pip install "whittaker[pl,altair]"   # the same, with Polars
pip install "whittaker[all]"         # everything
```

## Quick Start

```python
import whittaker as wk

co2 = wk.load_dataset("co2")

model = wk.GAM("co2 ~ s(t) + s(month, bs='cc', k=12)").fit(co2)
print(model.summary())
```

```
GAM fit summary
============================================================
Formula:    co2 ~ s(t) + s(month, bs='cc', k=12)
Family:     Gaussian(link='identity')
Inference:  GCV
Observations: 504
Coefficients: 20

Parametric coefficients:
  Term                       Estimate    Std.Err    t value    p-value
  ------------------------ ---------- ---------- ---------- ----------
  (Intercept)                349.3071     0.0172  20367.634    < 1e-16

Approximate significance of smooth terms:
  Term                        EDF Ref.df     Chi.sq    p-value
  ------------------------ ------ ------ ---------- ----------
  s(t)                       1.77      2 1411871.594    < 1e-16
  s(month, bs='cc', k=12)    8.02      9  17900.530    < 1e-16

Total EDF:  10.79
Scale est:  0.143054
Deviance:   70.5564
Null dev:   205200.9698
Dev. expl:  100.0%
GCV score:  0.146183
AIC:        461.03
BIC:        506.58
```

`s(t)` is a smooth of time, and `s(month, bs="cc")` is a cyclic smooth that makes December meet January. Their effective degrees of freedom (EDF) show how much each curve bends: the trend is close to a line, and the season uses most of its basis.

From here, the fitted model does the rest:

```python
model.plot()                                # an Altair chart of each term's partial effect
wk.check(model)                             # residual diagnostics, as in mgcv's gam.check()
model.predict(co2, se=True)                 # predictions with standard errors
model.predict(co2, interval="confidence")   # or with a confidence band
```

The data can be a Pandas or Polars DataFrame, a dict of arrays, or anything Narwhals supports.

[Get started with Whittaker →](https://rich-iannone.github.io/whittaker/user-guide/get-started.html)

## Every kind of smooth

Each kind of smooth is a basis, chosen with `bs=` in the formula. Whittaker has 18 of them, from the thin plate default to shape-constrained curves that can only rise, or only bend one way.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/smooths.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/smooths.light.svg" width="100%" alt="A grid of twelve real fits, one per kind of smooth, each with its band: thin plate s(x), cubic, P-spline, cyclic, adaptive, Gaussian process, random effect, factor smooth, a tensor product surface, monotone increasing, concave, and a Duchon spline surface.">
  </picture>
</p>

| Kind | `bs=` | Use it for |
| --- | --- | --- |
| Thin plate, cubic, P-spline | `"tp"`, `"cr"`, `"ps"` | General smooth curves (`"tp"` is the default) |
| Cyclic | `"cc"`, `"cp"` | Periodic effects like time of day or month of year |
| Shrinkage | `"ts"`, `"cs"` | Letting a term shrink away entirely (variable selection) |
| Adaptive | `"ad"` | Curves that are wiggly in some places and flat in others |
| Gaussian process, Duchon | `"gp"`, `"ds"` | Spatial and multidimensional smooths |
| Soap film, Markov random field | `"so"`, `"mrf"` | Irregular 2-D domains, and regions with neighbors |
| Random effect, factor smooth | `"re"`, `"fs"` | Group intercepts, and a curve per group |
| Shape-constrained | `"mpi"`, `"mpd"`, `"cx"`, `"cv"` | Curves that must only rise, only fall, or be convex or concave |

Smooths of two or more variables come from `s(x1, x2)` or tensor products (`te()`, `ti()` and `t2()`), and `by=` gives a separate curve for each level of a factor.

[Smooth terms →](https://rich-iannone.github.io/whittaker/user-guide/smooths.html)

## Families for any response

Not every response is a normal measurement. Choose a `family=` for counts (`Poisson`, `NegativeBinomial`), proportions (`Binomial`, `Beta`), positive and skewed values (`Gamma`, `InverseGaussian`, `Tweedie`), survival times (`CoxPH`), ordered and unordered categories (`OrderedCategorical`, `Multinomial`), and zero-inflated counts. There are 18 families in all, each with its own links.

[Response families →](https://rich-iannone.github.io/whittaker/user-guide/families.html)

## Four ways to draw a band

How sure is the model? Whittaker can answer with four different kinds of 90% band, each from a different model of the noise.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/bands.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/bands.light.svg" width="100%" alt="The mcycle data with four 90% bands taking turns. A GAM's prediction interval is one width everywhere, a GAMLSS location-scale model's band widens and narrows with the spread, and then come quantile regression and conformal prediction.">
  </picture>
</p>

```python
import numpy as np
import whittaker as wk

mcycle = wk.load_dataset("mcycle")
grid = {"times": np.linspace(0, 57, 200)}

# A prediction interval from a GAM: one width everywhere
gam = wk.GAM("accel ~ s(times, k=20)").fit(mcycle, method="REML")
pred = gam.predict(grid, interval="prediction", level=0.9)

# A location-scale model: the spread gets a smooth of its own
gamlss = wk.GAMLSS(
    formulas={"mu": "accel ~ s(times, k=20)", "sigma": "accel ~ s(times)"},
    family=wk.GaussianLS(),
).fit(mcycle)
params = gamlss.predict(grid).values  # {"mu": ..., "sigma": ...}

# Quantile regression: no distribution assumed
quant = wk.QuantileGAM("accel ~ s(times, k=15)", quantiles=[0.05, 0.5, 0.95]).fit(mcycle)
q = quant.predict(grid)  # q[0.05], q[0.5], q[0.95]

# Conformal prediction: coverage from held-out errors
conf = wk.conformal_fit("accel ~ s(times, k=20)", mcycle, method="cv+", level=0.9, seed=1)
band = conf.predict(grid)  # band.lower, band.upper
```

[Location, scale and shape →](https://rich-iannone.github.io/whittaker/user-guide/gamlss.html) · [Quantile GAMs →](https://rich-iannone.github.io/whittaker/user-guide/quantile.html) · [Conformal prediction →](https://rich-iannone.github.io/whittaker/user-guide/conformal.html)

## Bayesian smooths

A GAM is already a Bayesian model in disguise: the smoothing penalty is a prior on the curve. Fit with `method="MCMC"` and Whittaker samples the full posterior with NUTS, or use `method="VI"` for a fast variational approximation.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/posterior.dark.svg">
    <img src="https://raw.githubusercontent.com/rich-iannone/whittaker/main/assets/readme/posterior.light.svg" width="100%" alt="A Poisson GAM of fish counts against temperature fitted with NUTS. Posterior draws of the curve appear one by one, then their 95% credible band and mean. Beside it, four chains' traces for the depth coefficient, and the diagnostics: max R-hat 1.000, min ESS 1,681, 0 divergences, and an ELPD-LOO of -652.7.">
  </picture>
</p>

```python
import whittaker as wk

fish = wk.load_dataset("fish")

model = wk.GAM("count ~ s(temperature) + depth", family=wk.Poisson())
model.fit(fish, method="MCMC", mcmc_options={"n_chains": 4, "seed": 1})

model.summary()                                   # R-hat, ESS and acceptance, with the usual fit
model.loo(seed=1)                                 # PSIS-LOO: ELPD, p_LOO and Pareto k
model.ppc(seed=1)                                 # posterior predictive checks
model.predict(fish, interval="credible", seed=1)  # credible intervals
```

```
LOOResult
  ELPD_LOO:    -652.81  (SE 14.17)
  p_LOO:       7.38
  Bad k > 0.7: 0 / 300 observations
```

Models can be compared with `loo_compare()` and `waic_compare()`, and averaged with Bayesian `stacking()`. Chains run in parallel processes, so put scripts that sample behind an `if __name__ == "__main__":` guard.

[MCMC sampling →](https://rich-iannone.github.io/whittaker/user-guide/mcmc.html)

## Inference and diagnostics

Whittaker picks the smoothing parameters by GCV (the default, as in mgcv), REML or ML, and reports what you need to judge the fit:

- **Summaries** with approximate p-values for smooth terms, EDF, deviance explained, AIC and BIC
- **Model comparison** with `compare()`, and analysis of deviance with `model.anova(other)`
- **Diagnostics** with `wk.check()` (a Q-Q plot, residuals against fitted values, and more), and a basis-dimension check with `model.k_check()`
- **Simultaneous confidence bands**, derivatives of smooths, and smoothing-sensitivity analysis
- **Cross-validation** with `cross_validate()`

```python
small = wk.GAM("co2 ~ s(t)").fit(co2, method="REML")
full = wk.GAM("co2 ~ s(t) + s(month, bs='cc', k=12)").fit(co2, method="REML")
wk.compare(small, full)
```

```
Model Comparison (2 models, 504 observations)

  # Formula                               AIC     ΔAIC        BIC  Dev.Expl.   Adj.R²     EDF        GCV
--- ------------------------------ ---------- -------- ---------- ---------- -------- ------- ----------
  1 co2 ~ s(t) + s(month, bs='c...     473.02    +0.00     542.71    100.0%   0.9996    16.5   0.149750
  2 co2 ~ s(t)                        2271.33 +1798.31    2285.91     98.7%   0.9871     3.5   5.305544
```

## Large datasets

`BigGAM` fits by discretizing the covariates, like mgcv's `bam()`, so millions of rows fit in seconds. `PolarsGAM` streams a Polars `LazyFrame` or Parquet file, and `DuckDBGAM` streams a table or query from DuckDB.

```python
import polars as pl

model = wk.BigGAM("y ~ s(x1) + s(x2)").fit(df)
model = wk.PolarsGAM("y ~ s(x1) + s(x2)").fit(pl.scan_parquet("big.parquet"))
```

[Large datasets →](https://rich-iannone.github.io/whittaker/user-guide/large-datasets.html)

## And more

| | |
| --- | --- |
| **Causal effects** | `CausalGAM` estimates treatment effects by double machine learning, with GAMs for the confounders |
| **Streaming and functional data** | `StreamingGAM` updates as batches arrive, and `FunctionalGAM` takes whole curves as predictors |
| **Multiple responses** | `MultiResponseGAM` fits several outcomes together |
| **scikit-learn** | `GAMRegressor` and `GAMClassifier` work with pipelines, `cross_val_score()` and `GridSearchCV` |
| **Save, load and R** | `save_gam()` and `load_gam()` keep a fit on disk, and `to_mgcv_dict()` exports it in mgcv's layout for R |
| **Formulas in code** | Build model formulas programmatically instead of as strings |
| **Built-in datasets** | Ten datasets for examples and teaching, from `wk.load_dataset()` |

The [User Guide](https://rich-iannone.github.io/whittaker/user-guide/get-started.html) has 39 chapters on all of this, and the [Cookbook](https://rich-iannone.github.io/whittaker/cookbook/) has 51 short recipes.

## License

MIT © Richard Iannone
