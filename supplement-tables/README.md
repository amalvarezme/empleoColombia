# Further tables and figures of the supplement

This folder holds results that the supplement of the article "FORCE-Col: Explainable and Constrained Forecasting of Unemployment in Colombian Cities" names in one sentence or not at all.
They contain only summaries: no microdata of DANE and no row of the panel.
Models: FORCE-Col is the forecaster of the article. Files that use the forecaster without the sign of growth say so here or in their note.

| File | Content |
|---|---|
| [city-graduates.md](city-graduates.md) | Graduates of each city by field of study and share of private institutions (%). |
| [contradictions-by-city.md](contradictions-by-city.md) | How far the three rates forecast apart are from the identity u = 100(1-e/p). |
| [dominant-margin-and-reasons-by-period.md](dominant-margin-and-reasons-by-period.md) | Dominant margin and leading reasons by period. |
| [independences.md](independences.md) | Independences that the causal graph implies, tested on 2007 to 2012 in the 23 cities. |
| [groups-behind-change-intervals.md](groups-behind-change-intervals.md) | Division of the yearly change of unemployment by group of persons, with intervals (points). |
| [energy-by-group-phase.md](energy-by-group-phase.md) | Energy that each group of inputs adds to the distance between a city and its usual state, or removes from it, by phase at the origin. |
| [response-to-growth.md](response-to-growth.md) | Response of the forecast margins to a change of past growth, by member and horizon (points of unemployment). |
| [reasons-by-date.md](reasons-by-date.md) | Reasons of the two labor histories divided by date, one quarter ahead. |
| [shares-against-noise.md](shares-against-noise.md) | Shares of the yearly changes that are common to the 23 cities, to a survey region and to one city, against those that independent noise alone would give (%). |
| [pandemic-by-exposure.md](pandemic-by-exposure.md) | Change of unemployment and of its margins between cities one quartile distance apart in their exposure to the pandemic by sector, in points. |
| [persons-beside-effects.md](persons-beside-effects.md) | Contrasts of the payroll cut and of the minimum wage on what each group of persons adds to a margin, in points of unemployment. |
| [constraints-left-out.md](constraints-left-out.md) | Constraints examined for the forecaster and left out, with what the data showed. |
| [reason-report-marks.md](reason-report-marks.md) | Marks of the contrast between reasons and city reports, by group of inputs and margin. |
| [measures-by-region-period.md](measures-by-region-period.md) | Primary measures of three comparisons by period and by region: cost of the identity, dominant margin and direction of the reasons. |
| [ranks-by-city-and-year.md](ranks-by-city-and-year.md) | Mean rank of 21 methods by the error of unemployment, over 23 cities and over 12 years, with the p-value of FORCE-Col against each one. |
| [versions-with-data-on-people.md](versions-with-data-on-people.md) | Versions with data on people: error of unemployment one quarter ahead, log loss of the table model and hours. Forecaster without the sign of growth. |
| [training-loss.png](training-loss.png) | Loss of the attention network by epoch, on its training cases (left) and in its validation year (right). |
| [effect-payroll.png](effect-payroll.png) | Difference between cities by dose of the payroll cut, by year against 2012, in unemployment (a), its employment margin (b) and its participation margin (c), between cities one quartile distance apart in the dose. Bars: 95% intervals from the exchange of exposures between the 23 cities. |
| [margins-forecast-observed.png](margins-forecast-observed.png) | Margins of the change of unemployment one quarter ahead, observed and forecast by FORCE-Col, in points and by period. Each point is a city in a quarter. Points beyond 8 points in either margin are left out. |
| [attention-by-city.png](attention-by-city.png) | Attention of the forecaster to groups of series, mean of 55 quarters. (a) By city, in the order of the survey regions; the rows add up to 100, up to rounding. (b) Attention and size of the parts of the reason, both as shares among the five input groups. |
| [city-states.png](city-states.png) | Cities on two principal components, by survey region. (a) Employment and participation of twelve groups of persons, mean of the 24 quarters from 2007 to 2012. (b) Code learned for each city by the transformer for tables. Forecaster without the sign of growth in (b). |
