# Toy dataset `so3-toy-panel-v04`

Seeded synthetic panel for the proof of concept of protocol v04 (E1, E2 and E3). No city is real, and no value comes from a survey. The panel of v02 and v03 stays in `so3-toy-panel`, because stored results were made with it.

| Parameter | Value |
|---|---|
| Seed | 1701 |
| Cities and quarters | 23 made-up cities in five regions; 79 quarters, 2007Q1 to 2026Q3 |
| Inputs | Permits; demand, prices and money (5 series); taxes (2); local structure (2); graduates (12) |
| Late starts, as in the real sources | Relative inflation of ten cities in 2010Q1; expected growth in 2008Q2; production in 2007Q2; local structure in 2008Q1. The cells before are empty |
| Labor force | Thousands of persons by city; turns points into persons, never an input |
| Effects, noise and pandemic | As in `so3-toy-panel`: permits move employment, graduates move participation, the other blocks weigh little |

- `signal.csv`: permits lead the effect on employment in 87% of the cases, and graduates the effect on participation in 94%.
- `none.csv`: same inputs and noise, but no input moves anything.
- `truth.csv`: points that each block adds to each rate in the next quarter, in `signal.csv`.

**Limits.** The signal is stronger than what can be expected in the real cities. A good result shows that the code works, not that a hypothesis holds.

Regenerate: `python -I datasets/so3-toy-panel-v04/make_toy.py` (numpy). Check: the same command with `check`.

- `none.csv`: `c9884df347df4ef2cee9ac8d8f34eed736a604e998d9c696e737f715fd5c85e1`
- `signal.csv`: `4aa3ce323503eb24c0b0bba1ddbd36c7d22e949cd433f9fc8005d8c602fe1bea`
- `truth.csv`: `74a69df0542de2ffc87faa220d4ed06fefa6021dd08617eb7c4f90e6d94cd8a6`
