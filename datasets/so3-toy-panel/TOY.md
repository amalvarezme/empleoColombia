# Toy dataset `so3-toy-panel`

Seeded synthetic panel for the proof of concept of protocol v02 (E1, E2 and E3). No city is real, and no value comes from a survey. The generator of the `datasets` skill has no panel of rates, so this set has its own script, `make_toy.py`.

| Parameter | Value |
|---|---|
| Seed | 1701 |
| Cities and quarters | 23 made-up cities (C01 to C23) in five regions of 7, 4, 7, 4 and 1; 79 quarters, 2007Q1 to 2026Q3 |
| Inputs | Permits by city, activity, money and wages (2 series), taxes (2), graduates by city (12), already dated as usable at the origin |
| Order of the effects | The inputs of a quarter move employment and participation of the next one; 70% of a deviation stays each quarter |
| Noise | Common 0.15, city 0.35, survey error 0.30 points |
| Pandemic | Fall in the second quarter of 2020 that fades by a third each quarter |

## Files

- `signal.csv`: permits move employment and graduates move participation. The other inputs weigh little.
- `none.csv`: same inputs, noise, season and pandemic, but no input moves anything.
- `truth.csv`: points that each input block adds to each rate in the next quarter, in `signal.csv`. In `none.csv` all of them are zero.

## What it is for

- The two margins have to add up to the change of unemployment.
- In `signal.csv` the reasons have to name permits for employment and graduates for participation. Permits lead the effect on employment in 90% of the cases, and graduates the effect on participation in 95%.
- In `none.csv` the test of H5 has to accept rarely.

## Limits

The signal is much stronger than what can be expected in the real cities. A good result here shows that the code works, not that a hypothesis holds. Real outcomes after 2012 played no part in its design.

Regenerate: `python -I datasets/so3-toy-panel/make_toy.py` (numpy). Check: the same command with `check`.

- `none.csv`: `ad881a616291236a2c358e1e5c6cdaa46ac87450c9b90892065555dfedef93eb`
- `signal.csv`: `7551a359d3bb07b35e0e2bf4d4349aeb8145e06cf3d4358c4fc19fc63137fb1f`
- `truth.csv`: `96b56444dc64f1531c799a6c1b03fdba28faf7cc139f9edacec6e24efbd430e1`
