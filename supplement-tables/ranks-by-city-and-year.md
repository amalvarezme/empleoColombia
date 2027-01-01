# Mean rank of 21 methods by the error of unemployment, over 23 cities and over 12 years, with the p-value of FORCE-Col against each one.

| Method | One quarter ahead / Cities / Rank | One quarter ahead / Cities / p | One quarter ahead / Years / Rank | One quarter ahead / Years / p | Mean of one to four / Cities / Rank | Mean of one to four / Cities / p | Mean of one to four / Years / Rank | Mean of one to four / Years / p | Four quarters ahead / Cities / Rank | Four quarters ahead / Cities / p | Four quarters ahead / Years / Rank | Four quarters ahead / Years / p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FORCE-Col | 3.26 | – | 3.33 | – | 3.39 | – | 4.50 | – | 4.04 | – | 6.17 | – |
| TabICLv2 | 4.22 | 0.051 | 4.67 | 0.622 | 3.70 | 0.410 | 6.00 | 0.700 | 5.91 | 0.006 | 8.67 | 1.000 |
| TSMixer | 4.70 | 0.051 | 5.00 | 0.532 | 5.13 | 0.195 | 7.50 | 0.700 | 7.65 | 0.006 | 10.83 | 1.000 |
| PSANH network, linear part | 7.13 | 0.015 | 7.83 | 0.212 | 5.87 | 0.195 | 7.75 | 0.700 | 5.96 | 0.190 | 8.25 | 1.000 |
| PSANH network | 7.17 | 0.015 | 7.25 | 0.212 | 9.35 | <0.001 | 9.08 | 0.256 | 10.70 | <0.001 | 10.50 | 0.738 |
| PSANH | 7.35 | <0.001 | 7.67 | 0.012 | 8.17 | 0.002 | 7.92 | 0.171 | 9.61 | 0.002 | 9.42 | 0.410 |
| Boosting and SARIMA | 8.61 | <0.001 | 6.42 | 0.212 | 10.91 | <0.001 | 8.75 | 0.129 | 11.57 | <0.001 | 10.75 | 0.294 |
| Gradient boosting | 8.78 | <0.001 | 7.92 | 0.020 | 12.43 | <0.001 | 11.33 | 0.016 | 12.91 | <0.001 | 12.42 | 0.058 |
| AutoETS | 9.61 | 0.008 | 9.50 | 0.020 | 7.00 | 0.004 | 7.33 | 0.129 | 7.96 | 0.002 | 8.08 | 1.000 |
| Chronos-2 | 10.96 | <0.001 | 12.92 | 0.010 | 9.22 | <0.001 | 10.67 | 0.044 | 9.87 | <0.001 | 11.08 | 0.242 |
| LSTNet and SARIMA | 11.04 | <0.001 | 11.83 | 0.010 | 9.35 | <0.001 | 8.33 | 0.129 | 11.52 | <0.001 | 9.00 | 0.410 |
| LSTNet | 11.30 | <0.001 | 12.00 | 0.012 | 9.43 | <0.001 | 8.33 | 0.068 | 11.48 | <0.001 | 8.58 | 0.470 |
| TabPFN-TS | 11.78 | <0.001 | 13.33 | 0.010 | 12.57 | <0.001 | 12.92 | 0.010 | 13.91 | <0.001 | 14.33 | 0.018 |
| Local linear | 11.87 | <0.001 | 12.50 | 0.012 | 16.65 | <0.001 | 17.17 | 0.010 | 17.35 | <0.001 | 19.08 | 0.010 |
| Ridge and SARIMA | 12.00 | <0.001 | 11.42 | 0.010 | 12.61 | <0.001 | 10.00 | 0.110 | 13.70 | <0.001 | 10.08 | 0.410 |
| Pooled ridge | 12.91 | <0.001 | 11.75 | 0.012 | 14.57 | <0.001 | 12.58 | 0.054 | 15.48 | <0.001 | 11.00 | 0.769 |
| SARIMA | 15.35 | <0.001 | 16.25 | 0.010 | 14.26 | <0.001 | 15.75 | 0.016 | 13.78 | 0.002 | 14.33 | 0.078 |
| AutoARIMA | 16.26 | <0.001 | 16.67 | 0.010 | 15.00 | <0.001 | 16.50 | 0.010 | 14.52 | <0.001 | 16.25 | 0.010 |
| Linear panel | 17.78 | <0.001 | 14.08 | 0.020 | 18.61 | <0.001 | 16.50 | 0.044 | 19.30 | <0.001 | 16.00 | 0.349 |
| Persistence | 19.00 | <0.001 | 19.33 | 0.010 | 17.04 | <0.001 | 16.83 | 0.021 | 6.89 | 0.004 | 8.08 | 1.000 |
| Seasonal naive | 19.91 | <0.001 | 19.33 | 0.010 | 15.74 | <0.001 | 15.25 | 0.010 | 6.89 | 0.004 | 8.08 | 1.000 |

Note. Rank 1 is the lowest error. p-value: Wilcoxon signed-rank test of FORCE-Col against the row, two-sided, with the Holm correction over 20 methods, significant below 0.05. The Friedman test over the 21 methods gives p-values below 0.001 in the six columns of ranks. Cities share shocks, so the tests by city overstate the evidence. One quarter ahead FORCE-Col has the lower error in 15 cities against TabICLv2 and in 15 against TSMixer. Its members and versions are not ranked.
