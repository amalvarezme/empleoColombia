# FORCE-Col

Article, LaTeX sources and code of *FORCE-Col: Explainable and Constrained Forecasting of Unemployment in Colombian Cities*: a constrained forecaster of unemployment, employment and participation in 23 cities, its reasons divided by margin, their agreement with city reports read by three language models, and contrasts of dated shocks under a causal graph.

The forecaster keeps two constraints: the three rates always satisfy their accounting identity, and slower growth does not lower the forecast of unemployment (`GROWTH` and `SIGN` in `src/City_Margins/forecaster.py`; the networks learn the second through a penalty, so small departures can remain). Forecasts made before the data are published are in the [releases](https://github.com/amalvarezme/empleoColombia/releases).

The article is a draft and has not been peer reviewed: [article](https://amalvarezme.github.io/empleoColombia/paper.pdf), [supplement](https://amalvarezme.github.io/empleoColombia/supplement.pdf). A shorter version of 20 pages in two columns, with the same results: [short article](https://amalvarezme.github.io/empleoColombia/paper-short.pdf), [its supplement](https://amalvarezme.github.io/empleoColombia/supplement-short.pdf).

## Article and sources

| Version | PDF | LaTeX sources |
|---|---|---|
| Article (preprint layout) | [`paper/main.pdf`](paper/main.pdf) | [`paper/main.tex`](paper/main.tex), `paper/refs.bib`, `paper/Figures/` |
| Supplement | [`paper/supplement/supplement.pdf`](paper/supplement/supplement.pdf) | [`paper/supplement/`](paper/supplement/) |
| Shorter version, in a journal layout | [`paper/journal/article.pdf`](paper/journal/article.pdf) | [`paper/journal/`](paper/journal/) |
| Its supplement | [`paper/journal/supplement/supplement.pdf`](paper/journal/supplement/supplement.pdf) | [`paper/journal/supplement/`](paper/journal/supplement/) |

To compile any of them, run `latexmk -pdf` on its `.tex` file inside its folder.

## Research workspace

The study is managed with [papersmith](https://github.com/LIAUNAL/papersmith-ai) (`smith`, 0.93.2). [Its dashboard](https://amalvarezme.github.io/empleoColombia/) is a dated, read-only snapshot of the complete workspace. The repository holds the configuration (`papersmith.yaml`, `.papersmith/`, `skills/`, `sections/`), the current proposal (`proposals/`) and experiment protocol (`experiments/`), and the pool of references (`sota-pool/`). After cloning, run `npm install` once, then `smith status .` checks the workspace and `smith ui .` opens it. The results with observed rates, the internal reviews and their records stay in the local workspace, so a clone shows the phases that depend on them as pending.

## Try it without the real data

```
python -m venv .venv && . .venv/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt captum==0.9.0 && pip install -e . --no-deps
OMP_NUM_THREADS=1 python -m pytest -q
```

The tests use two synthetic panels with made-up cities (`datasets/so3-toy-panel*`). A good result on them shows that the code works, not that a finding of the article holds.

Other parts need more packages: `matplotlib` for the figures, `openpyxl` to build the panel, `tabicl` and `chronos-forecasting` for the pretrained models (versions in `REPLICATION.md`), and `umap-learn` for the map of persons. The readers of the city reports call the programs of three providers with the account of whoever runs them.

## What is here

| Folder | Content |
|---|---|
| `src/City_Margins` | Identity of the three rates, constrained forecaster, margins, reasons, scores, and contrasts of the shocks |
| `src/City_Margins_Benchmark` | Runs of the study, comparison with pretrained models, city reports, survey of persons, regions |
| `src/so3_baselines` | Comparison methods; their origin and license are in `REPLICATION.md` |
| `datasets/so3-city-panel` | Program that builds the panel from the public files, and its dictionary |
| `datasets/so3-toy-panel*` | Synthetic panels and the programs that make them |
| `scripts/analysis` | Readings, tables and figures of the article and the supplement |
| `supplement-tables` | Further result tables and figures that the supplement names, summaries only |
| `tests` | Tests of the code |
| `paper` | LaTeX sources and PDF of the article, its supplement and the shorter version |
| `proposals`, `experiments`, `sota-pool` | Current proposal, experiment protocol and pool of references |
| `skills`, `sections`, `env`, `.papersmith` | Workspace of papersmith |

## What is not here

- **The panel of cities and any result that holds observed rates.** The terms of the Departamento Administrativo Nacional de Estadística (DANE, www.dane.gov.co) forbid passing its data to others without written permission.
- **The city reports and the answers of the language models.** The reports are public documents of DANE and Banco de la República.
- **Trained models and the settings of the remote sessions.**

To build the panel, download these files and run `datasets/so3-city-panel/make_panel.py` (its first lines say how):

| Source | Files |
|---|---|
| DANE | Household survey (GEIH) and its annex by city, building permits (ELIC), activity index (ISE), consumer prices (IPC), department accounts |
| DIAN | Monthly revenue by type of tax |
| Ministry of Education, SNIES | Graduates and enrolled students |
| Banco de la República | Policy interest rate |
| International Monetary Fund | World Economic Outlook, past releases |

The annexes of DANE change with each release, so a new download may not give the same figures. In the scripts, `real-2026-r3` is the folder of results of the constrained forecaster and `real-2026-r2` that of the version without the sign of growth; `so3_signed_*.py` make and check the first. Some scripts also need files that are not public here: `so3_local_biplot.py` and `so3_fig_biplot.py` import `ulbiplot.py` from an earlier study of the authors, and `so3_causal_evidence.py` checks its quotes against local copies of the cited papers.

## License

The code is under the MIT license (`LICENSE`). It does not cover the article, whose text and figures belong to their authors, the papersmith tooling in `skills/`, `sections/` and `env/`, which keeps its own license, the data of the sources above, nor the packages and pretrained models that the code calls, which keep their own licenses (`src/so3_baselines/REPLICATION.md`).
