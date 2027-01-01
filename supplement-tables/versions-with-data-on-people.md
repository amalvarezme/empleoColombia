# Versions with data on people: error of unemployment one quarter ahead, log loss of the table model and hours.

| Version | Error, points / 2013–19 | Error, points / 2022–26 | Log loss / 2013–19 | Log loss / 2022–26 | Hours / Forecast | Hours / Table |
|---|---|---|---|---|---|---|
| Reference version | 0.856 | 1.035 | – | – | 0.50* | – |
| With city name | 0.856 | – | – | – | 0.71 | – |
| With group rates | 0.860 | – | – | – | 1.72 | – |
| With gated traits | 0.847 | 1.034 | – | – | 1.38 | – |
| Table model, trees | 0.864 | – | 0.687 | 0.684 | 0.90 | 0.04 |
| Table model, TabNet | 0.868 | – | 0.696 | 0.694 | 0.88 | 1.22 |
| Table model, transformer | 0.863 | – | 0.696 | 0.698 | 0.90 | 1.01 |
| TabPFN-TS (outside) | 0.973 | 1.194 | – | – | 0.78 | – |

Note. Error in points, by origin. Dash: not a table model, or, for 2022 to 2026, not scored because only the chosen version and the reference are scored there. Hours are wall time of the logs on one shared machine; those of the reference version (*) include the other versions of its run.
