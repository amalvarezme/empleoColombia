# Comparison methods of experiment E1

Protocol: `experiments-forecasts-reasons-and-shock-effects-for-23-colombian-cities-v05.md`. Prepared from 26 to 28 December 2026 on synthetic data only. No real outcome was read.

## Code search and route

| Method | Published code | License | Route |
|---|---|---|---|
| Seasonal naive, AutoARIMA, AutoETS | statsforecast 2.1.1 (https://github.com/Nixtla/statsforecast) | Apache-2.0 | Used as published, pinned in `pyproject.toml` |
| Pooled linear panel with city effects | statsmodels 0.15.0 (https://github.com/statsmodels/statsmodels) | BSD-3-Clause | `WLS` of the library; the design is ours |
| Persistence, local linear, SARIMA, pooled ridge, gradient boosting | First study, by the same author, local repository `hamiltonianEconomia`: `datasets/mixed-panel/{mixed,seasonal}.py`, `Unemployment_Forecast/{baselines,families}.py` | Own code | Written again for this panel (`studies.py`), and compared with that code |
| LSTNet, network of PSANH with ridge and with the linear part of LSTNet | First study: `datasets/mixed-panel/{lstnet,arch,seasonal,posthoc}.py`. LSTNet was published at https://github.com/laiguokun/LSTNet | Own code; the authors' repository was a reference only | Written again (`study_nets.py`), and compared with the code of the first study |
| TSMixer, compact | Second study, by the same author: `FG-TPL/Benchmarks/multi-output-forecasters/nets.py` in github.com/amalvarezme/ExplicableMLempleo | Apache-2.0 | Written again (`study_nets.py`) inside the training of PTAH |
| TabICLv2 | `tabicl` 2.2.1 (https://github.com/soda-inria/tabicl), weights `tabicl-regressor-v2-20260212.ckpt`, snapshot `4dcd344e` | BSD-3-Clause | Called (`City_Margins_Benchmark/pretrained.py`) with the settings of the second study: table of the trees, 4 estimators, median. It takes no weights, so 2020 and 2021 count as any other year |
| Chronos-2 | `chronos-forecasting` 3.0.0 (https://github.com/amazon-science/chronos-forecasting), snapshot `915ec436` of `amazon/chronos-2` | Apache-2.0 | Called without training, median, with the other rates and the inputs as series of the past. The flags do not enter, as in the second study |
| Correction to the identity (arXiv 2510.21249) | nlcReco, commit `db61013c2c6edbd9ea0e77572853513918d66fd4` (https://github.com/danigiro/nlcReco) | GPL-3 | Written again in Python from the paper, and compared with the package |

**Why the correction was written again.** The package is in R and the rest of the study in Python. Its function `csnlc()` also stops with the present version of its own dependency (FoReco 1.3.1 no longer has `new_foreco_info()`). Its solver, `nlc()`, does run, and gave the reference values of `tests/reference/`. The repository that the paper names for its results, `danigiro/nlcr`, was not found on 26 December 2026.

## Correspondence

| Choice | Value | Source | Verdict |
|---|---|---|---|
| Objective and constraint of the correction | Weighted squares, subject to the identity | Paper, Eqs. 1 and 2 | match |
| Algorithm | SLSQP | Paper, Section 3 and Algorithm 1; it names SciPy as the Python version | match |
| Scale of the solver | Problem divided by the Cholesky factor of W | Not in the paper; same minimum | unspecified: without it, SciPy did not converge in some cases |
| Weight matrix | `ols`, `wls`, `shr`; `ols` is the default | Paper, Section 3; default of `csnlc()` | match |
| Shrinkage | Formula of `FoReco::shrink_estim`, moments not centered | Package | match |
| Tolerance | 1e-10 on the objective | Not in the paper; the package uses 1e-6 on the solution | unspecified |
| Settings of AutoARIMA and AutoETS | Defaults, season of 4 quarters | Protocol: defaults of the libraries | match |
| Refit | Once a year, with the quarters before that year; the state is updated at each origin with `forward()` | Protocol, table of the reference version. It does not say it for the baselines | unspecified: same calendar as the forecaster; `--refit origin` is available |
| Year of a refit | Given by the origin, not by the target | Not in the protocol | unspecified: by target, horizons 2 to 4 would use quarters after their origin |
| Inputs of the linear panel | 8 quarters of employment and participation, the 7 blocks at the origin, flags, quarter of the target, city | Protocol: same information | match |
| Share of fields left out | `share_other`, because the shares add up to one | Not in the protocol | unspecified |
| Flag not raised before the refit | No coefficient | Not in the protocol | unspecified |
| Weight of 2020 and 2021 | `1 / kappa2` with seasonal-naive errors scaled by city, only with quarters before the refit | Code of the first study (`covid.py`, `seasonal.py`) | deviation: 8 flagged quarters instead of 4, as in proposal r05; one weight for each rate; never above 1; it also enters the linear panel, which the first study fitted without weights |
| Statistical methods and the pandemic | No weight; the libraries do not take one | Protocol: defaults | match |

### Methods of the two studies

| Choice | Value | Verdict |
|---|---|---|
| Window | 8 quarters of the three rates and two flags; the fitted rate goes first | match; the studies also gave masks, constant here because nothing is missing |
| Outside inputs | One value at the origin, in the ridge part and in the last layer of each network; not in the convolution | deviation: the studies had a window of each series |
| City and region | In the place of country and group | match with the protocol |
| Partition | Refit each year; validation on the four origins before it; inner training ends one year earlier | match with the protocol; the published first study cut by year of the target |
| Penalty of the network of PSANH | The one of the plain ridge, chosen on the same validation segment | match |
| SARIMA | One segment for the whole series | deviation: the studies cut the series at the change of sample; here the national office joined it |
| SARIMA for participation | The other two rates of four quarters before | extension stated in the protocol |
| Means with SARIMA | Mean of the two changes, for each rate | match for unemployment; extension for participation |
| TSMixer | Training, hidden series, linear path and context of the transformer of PTAH | match with the second study, where both shared them |

## Tested

`.venv/bin/python -m pytest` (all the levels, about 3 minutes; `test_baselines.py` and `test_studies.py` hold what follows):

- calendar: 47 and 55 scored quarters, 368 cases in the first training, each origin forecast once;
- no method changes its forecast when later quarters are replaced;
- seasonal naive equals the same quarter of the year before, and a refit at each origin equals the library alone;
- the linear panel recovers a rule without noise, and permits and the other inputs help in `signal.csv` and not in `none.csv`;
- the correction equals nlcReco in 180 cases within 0.0001 points, meets the identity and meets the first-order condition.

- on the synthetic panel without outside inputs, ridge, boosting, local linear and SARIMA equal the code of the first study (1e-6 points or less), and so do the networks with the same weights (2e-4 or less; `tests/reference/studies.py` writes the values);
- no method of the studies changes a forecast when quarters after its origin are altered, and the choice of epochs and penalty does not see them either.

Not compared: a whole training of a network against the study, TSMixer against the code of the second study, and the methods with outside inputs, which the studies read in another form.

Four faults were planted on purpose (two leaks of the future, a wrong flag and a wrong gradient). Each one made at least two tests fail.

`OPENBLAS_NUM_THREADS=1 python -m so3_baselines.run PANEL.csv OUT.csv` writes all the forecasts. On the synthetic panel it took 26 seconds with 8 processes, 21 of them in AutoARIMA.

## Known limits

- **After the pandemic, the linear panel is weak.** Its window of eight quarters still holds 2020 and 2021 when it forecasts 2022. On the synthetic panel its error for unemployment is 3.2 points in 2022 and about 1 point in 2013 to 2019. It will rarely be the best reference in that year.
- **In the proof of concept, the linear panel has more columns than its data can separate.** Training up to 2010 leaves 8 target quarters at one quarter ahead and 5 at four. The library then returns the solution of least norm. Its yearly spread in 2011 and 2012 does not stand for the main test.
- AutoARIMA and AutoETS were not audited against their original papers, which are not ingested. What was checked is how they are used here.
- The methods of E6 (TabNet, the transformer for tables, TabPFN-TS) are not prepared.

## Regenerate the reference values

`Rscript tests/reference/nlcreco.R tests/reference`, with R 4.6.2, nloptr 2.2.1, FoReco 1.3.1 and nlcReco at the commit above. R is not needed to run the tests.
