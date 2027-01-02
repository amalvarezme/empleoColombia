<!-- proposal-workspace:artifact:v1 -->
# Forecasts, reasons and shock effects for 23 Colombian cities

## Experimental protocol for the four hypotheses and the estimated effects of proposal r12

Forecasts, reasons and shock effects for 23 Colombian cities. Experimental protocol for the four hypotheses and the estimated effects of proposal r12.

**Dataset:** DANE household survey (GEIH), 23 cities, 79 quarters that do not overlap, 2007Q1 to 2026Q3; first origin after 24 quarters; 47 quarters scored, 2013Q1 to 2026Q3 without 2020 and 2021

**Validation scheme:** one-sided exchange-of-signs test over 12 blocks of one year on the city-averaged difference; 5 seeds per neural model; 5 repetitions of the whole rolling evaluation, one per seed

**Authority.** This protocol tests the claims of `research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r12.md`. It fixes what that proposal left open. E1 to E8 had been run under versions 07 to 09 with PTAH without the sign of growth. This version changes the forecaster, so everything that reads it is calculated again, on the same quarters and with the same tests, limits and seeds: E1, E2, E3, the marks of the reasons in E4, the second estimate of E5 and E7. It is a repetition after the results were known, not a second independent test, and the paper gives the earlier results beside the new ones. E6, the first estimate of E5 and E8 do not read the new forecaster and keep their results.

## Claims and experiments

- H1, coherent forecast at little cost: [tests:E1]. Core.
- H2, dominant margin named better than by simple references: [tests:E2]. Core.
- H5, reasons divided by margin: [tests:E3]. Core.
- H3, movements recorded by city reports: [tests:E4]. Core, only if enough reports are usable.
- Size of the effects of two shocks, an estimate without a verdict (H4 until version 04): [tests:E5]. Core.
- Value of data on people and of models for tables, and groups behind each change: [tests:E6]. Ablation, no verdict.
- Regions, periods, two economic readings, phases of the labor market and forecasts of the present: [tests:E7]. Optional, descriptive.
- Size of the effect of the yearly rises of the minimum wage, an estimate without a verdict: [tests:E8]. Core, added in version 08 after the results of E1 to E7 were known.

## Freeze and order of work

1. The published version of this file, with its hash, is the frozen design. A later change needs a new version with its reason.
2. The proof of concept uses the synthetic panel and the real quarters of 2007 to 2012 only. Outcomes after 2012 are opened after the operator approves it.
3. E1 and E2 read the same stored forecasts. E3 has its own training, explained there. E6 runs after their verdicts are stored.
4. Each hypothesis is tested once with each forecaster. A repeated run replaces a result only if the first one failed for a technical reason that is written down, or if the forecaster of the study changes by a new version of this file, as in version 10. The replaced results stay stored and are reported.
5. Three facts had to be settled before the proof of concept is approved, without reading any outcome after 2012. *Informality:* settled. The official dictionaries of 2007, 2012, 2019, 2021, 2024 and 2026 ask the same question on pensions to all the employed, and the files of July to September of 2019, 2021 and 2024 hold the same three codes, with less than 0.5% unanswered (`docs/probes/so3_pension_codes.py`). One definition is used. *Bounds of the effects:* calculated on 2007 to 2012, they exceed the limit of version 04, so H4 is withdrawn as its rule said. *Power of H1:* pending, from the real quarters of the proof of concept.
6. The verdict of H1 is read first, because it decides how those of H2, H3 and H5 are written.

## What is new and what is a tool

One forecaster is proposed: PTAH, of the second study, trained under two constraints, the identity between the three rates and the sign of growth (equations 2, 3, 29 and 30 of proposal r12). The other methods are base methods. Four contributions are tested or described:

| Experiment and contribution | What could empty it |
|---|---|
| E1, E6, E7. A forecaster for the 23 cities with several kinds of sources, under one partition, the identity and the sign of growth | The sources are not usable at the origin, one of the constraints costs too much, or the forecast still answers a slowdown the wrong way |
| E2, E3. Reasons divided by margin. The confirmation by two attribution methods and two families of models is a tool | One undivided reason, or one reason with its sign changed for participation, says the same |
| E4. Reasons set against documents of the city | Reports of other cities say the same, or there are too few |
| E5. Effects of two shocks under a causal graph, in the same margins as the reasons, set beside evidence of other kinds | The interval of the effect holds everything, or the graph leaves an open path |

The confirmation by two methods and the reading of reports come from the second study. What is added is the division by margin, the cities, and the join with the effects.

| Kind of source | Content | Enters the forecast |
|---|---|---|
| Labor series of the city | Employment, participation; unemployment from the identity | Yes |
| Administrative records of the city | Building permits; graduates by level, field and type of institution; enrolment at SENA | Yes |
| Department and prices of the city | Production of the department; inflation of the city minus the national one | Yes |
| National series | Activity, growth expected by the IMF, policy rate, taxes | Yes |
| Structure of the city, from the survey files | Informality; minimum wage against local wages; both one year late | Yes, and never as the leading reason |
| Table of people | Sex, age, education, stratum, from the survey files | Only in the experiment on people |
| Documents | Reports of the city; studies, laws and decrees | No. Reports check reasons; studies and laws support the edges of the graph |

## Partition

**Framework.** Time-series cross-validation with a forecast origin that moves forward and a training window that grows, the scheme of the two earlier studies (10.1016/j.ijforecast.2021.11.001). A fold is one test year. It has the three segments of those studies, training, validation and test, and a last fit on training and validation together. The same folds serve every method, every city and every horizon.

Time is cut by the origin of the forecast, never by the year of its target, and never at random. In the national study some folds were cut by the year of the target; from two to four quarters ahead, some models had then seen outcomes later than the origin, and so had the choice of epochs. The rule here is: no model, no choice and no scale uses a quarter after the first origin it serves.

| Segment, for the test year Y | Origins | Targets |
|---|---|---|
| Inner training | Before the last quarter of the year two before Y | Up to that same quarter |
| Validation, only to choose epochs or a penalty | From that same quarter to the third quarter of the year before Y | Up to the last quarter of the year before Y |
| Final training, with the choice fixed | Before the last quarter of the year before Y | Up to that same quarter |
| Test | From the last quarter of the year before Y to the third quarter of Y | One to four quarters after each origin |

- **Folds.** Y goes from 2013 to 2026: 14 folds, 12 of them scored, because 2020 and 2021 are shown apart. The first inner training has 12 target quarters by city at one quarter ahead, and the first final training has 16. Each validation segment has 230 cells of city, origin and horizon (92, 69, 46 and 23 at one to four quarters, since its targets stop before Y), and each complete test segment has 368. The fold of 2026 has fewer, because its targets stop at the third quarter.
- **Example, Y = 2013.** Inner training: origins before the last quarter of 2011. Validation: origins from the last quarter of 2011 to the third of 2012, targets up to the last of 2012. Final training: every target up to the last quarter of 2012. Test: origins from the last quarter of 2012 to the third of 2013.
- **Several outputs.** The four horizons are forecast from one origin by models of the same fold. A target four quarters after the last test origin falls in the next year; it is scored in the fold of its origin.
- **Reasons.** E3 moves its origin by one quarter instead of one year and leaves out of each training the outcomes of the past origins, for the reason given there.
- **All methods.** PTAH and every comparator use this cut. A method that is fitted at every origin uses the quarters up to that origin.
- **Scales, averages and weights.** The standard deviations, the own mean of the graduates, the thresholds of a stable movement and the weight of the pandemic are calculated again for the inner and for the final training, each with its own quarters.
- **Check.** An automatic test changes every value after an origin and requires the same forecasts, reasons, epochs and references. A method enters the study only after it passes.

| Where the future could enter | What closes it |
|---|---|
| Folds cut by the year of the target | Folds are cut by the origin; no training target is later than the first origin served |
| Choice of epochs or penalty | Validation targets stop at the end of the final training |
| Scales, city means, own means, pandemic weights | Calculated again in each training, inner and final |
| Seasonal models fitted at each origin | They read the quarters up to that origin |
| Values not yet published at the origin | Release rule of the data sheet |
| Reasons that remember the outcome of their reference | Outcomes of the past origins are left out of the training that gives the reasons |
| Usual state and scales of the phase plane | Earlier quarters only, for each origin |
| Models trained beforehand | The one trained on real series is ranked apart; the one for tables saw only synthetic tables |
| Reports written after the origin | They never enter a forecast |
| Controls and edges of the causal graph | Measured before the shock; the graph is closed before later outcomes are opened |
| Series spliced or revised by DANE | Not closed: the test is out of sample, not in real time |
| Settings chosen in the earlier studies | Not closed: declared below, with the recent years shown apart |

- **Design chosen before.** The settings of PTAH were chosen with errors of 2012 to 2021 in 28 economies, and those of PSANH with errors of 2012 to 2018, although its choice was settled when the errors of 2023 to 2026 were already known. Colombia, as a country, is one of the 28, and both studies scored 2023 to 2025. No city was used, but the test years are not fully independent of the design. The 19 quarters of 2022 to 2026 are therefore also reported apart, without a test, because they are only 5 years.

## The reference version

It carries H1, H2 and H5. It is the constrained forecaster of proposal r12. It starts from PTAH, of the second study: the mean of boosted trees and a transformer with exogenous inputs, one model for the 23 cities. PTAH is chosen for what the explanation needs, before any error is seen: its two members read every input and belong to different families, so each reason can be asked twice. PSANH does not allow it, because its SARIMA member reads no outside input. Two constraints are added:

- *Identity.* Employment follows from unemployment and participation, both fitted.
- *Sign of growth.* When national activity, production of the department or expected growth is lower and everything else is equal, forecast unemployment is not lower and forecast participation is not higher; employment is then not higher either.

The version without the sign, with everything else equal, is the ablation of the second constraint. It was the reference version until version 09.

| Parameter | Value |
|---|---|
| Targets | Change of unemployment and of participation, 1 to 4 quarters ahead; employment from the identity |
| Window | 8 quarters |
| First training | 24 quarters, 2007 to 2012; the window leaves 16 target quarters by city |
| Refit, E1 and E2 | Every year, before the first quarter, with all earlier quarters |
| Refit, E3 | Once for each scored quarter, with the same span and without the outcomes of its 3 past origins |
| Trees | HistGradientBoosting, absolute error, 200 iterations, rate 0.05, 8 leaves, 20 cases by leaf, L2 of 1 |
| Transformer | TimeXer type, width 32, up to 150 epochs, AdamW, rate 0.004, decay 0.03; the validation segment chooses the epochs; mean of 3 networks |
| Sign of growth, trees | Monotone splits on the three series of growth, decreasing for unemployment and increasing for participation, and for employment in the free version |
| Sign of growth, transformer | Penalty of weight 5 on the changes of the wrong sign, in units of the city, on the first 64 cases of each batch; growth lowered in common by 0 to 3 points in half of the cases, and each series, with probability one half, by up to 4 more; dropout off while it is read; its own random numbers, so the rest of the training draws the same ones as without it |
| Repetitions | 5, with networks started from seeds 1701 to 1705, 1711 to 1715 and 1721 to 1725 |
| Weight of 2020 and 2021 in training | The rule of the first study: the seasonal-naive error of those quarters sets a lower weight, calculated only with the quarters of each training |
| Past origins | 3, same quarter of the year; one that falls in 2020 or 2021, or whose target does, is replaced by the next earlier year, as in proposal r09 |
| Season | Kept in the data; the quarter enters as context |

These settings come from the code of the second study and are not tuned here. Those of the sign of growth were written before its training and were not searched. No hyperparameter search is planned: the first training has 368 cases by horizon, too few for an inner validation that would separate settings. The comparators keep the settings of the study or library they come from.

**Rule of adoption of the sign, written on 31 December 2026 before its training** (`docs/SO3-SIGNED-GROWTH-RULES.md`). With growth and expected growth lowered by 2 points, fewer than 5% of the forecasts move by more than 0.05 points the wrong way; one quarter ahead, the upper one-sided 95% bound of the extra error against the version without the sign is below 0.10 points in unemployment and 0.03 in employment; at two to four quarters the error of unemployment grows by no more than 0.10 points. Two versions were written. The one that fits unemployment and employment was named first and failed in employment (bound 0.049). The one that fits unemployment and participation met the three conditions (no wrong movement; bounds 0.020 and 0.018; at most 0.013 points more) and is the one adopted. The comparison with the version without the sign used the same quarters as the tests.

**Inputs.** Seven groups enter the exact division, which needs 128 combinations. The context (region, quarter, break flags, scale and city) keeps the values of the case, so a flag can never be a reason.

| Parameter | Content | May lead a reason in H5 |
|---|---|---|
| Employment history | Employment rate, 8 quarters | No |
| Participation history | Participation rate, 8 quarters | No |
| Building permits | Area approved in the city area, growth of the last 4 quarters over the 4 before | Yes |
| Demand, prices and money | Yearly growth of the national activity index; yearly growth of the production of the department without mining; yearly inflation of the city minus the national one; growth expected by the IMF over the next 4 quarters; policy rate | Yes |
| Taxes | Real income tax and value-added tax, national, sum of 12 months, yearly growth | Yes |
| Local structure | Share of the employed who pay no pension contribution, year before; legal minimum wage of the quarter over the 70th percentile of wages in the city, year before | No |
| Graduates | City area, in-person programs, without SENA, per 1,000 people of working age, divided by the own mean of the city in the training quarters: technical and technological, university, postgraduate; shares of six broad fields; private share by level; virtual and distance programs apart. Yearly growth, in logs, of the students enrolled in person at SENA | Yes |

The release rule and the source of each input are in the data sheet. An input that cannot be extended to 2026 leaves the 47 quarters, not only the last ones. School leavers, stratum and shares of the survey of the origin quarter stay out.

**What changed in the inputs, and why.** Version 03 had seven blocks too. The activity index and the policy rate now share a block with three new series, and the national real minimum wage gives way to the same wage measured against local wages. The number of combinations stays at 128. The new series were chosen because economic theory names them and because most differ between cities, before any look at their relation with an outcome. None is expected to lower the error: in the second study six further series changed it by an amount that was not established.

**Rule for the added series.** They stay in the reference version whatever the error says, because a reason can only name what the forecaster reads. Every method that reads outside inputs is fitted with and without them, and both errors are reported. This rule is fixed before any real error is seen.

**Local structure may not lead.** Informality and local wages come from the same interviews as the past states of the city, so part of an agreement with a past state could be shared survey error. The block enters the division, and its parts are shown.

**One definition of informality.** The official one starts in 2021. The share of the employed who pay no pension contribution can be asked of every year if the question did not change. This was checked on the questionnaires and on the survey files; after 2012 only the question, its filter and its codes were read, and no rate was calculated. They did not change, so the block stays. A retired worker who no longer contributes is not counted as informal.

**Missing values.** The reference version accepts three gaps, and the reader of the panel refuses any other. Ten cities have no yearly inflation before the last quarter of 2009. Informality and the relative minimum wage are missing in 2007, because they need the survey of 2006. The inflation of Quibdo is missing from the first quarter of 2019, because DANE stopped publishing it after December 2018. They enter as missing and are never filled in, nor replaced by the inflation of other urban areas. A series that a case lacks at its origin is also erased from its past origins, so its part is zero: the end of a series is not a reason. The rest of the block keeps its part, and Quibdo stays in every average.

**Production without mining.** Oil and coal move the production of Meta, Cesar and La Guajira without moving the jobs of their capitals by the same measure. Mining is left out in every department, not only in those.

**Why graduates are divided by the own mean.** As a level, the size of a city hides the change within it. On the synthetic panel, where graduates are the known leading input of the participation margin, the method named the right input in 46% of the cases with levels and in 76% with the own mean (eight quarters, one repetition, `docs/probes/so3_toy_graduates_scale.py`). A mean below 0.1 per 1,000 is replaced by 0.1, so that a city with almost no graduates of a level does not give extreme values.

**Why SENA is left out of the graduates.** The public training service reports no graduates in 2005 to 2010 and between 45,000 and 91,000 a year from 2011 to 2017, as many as all the other in-person technical and technological programs together or more. The change is one of reporting, and would enter as a jump of technical graduates in 2013, the first year scored. It is left out in every year, so the technical level describes the other institutions. In a first training that ends in 2012 the series would be empty, and from 2013 to 2015 its past origins would lack it in part or in whole, so its start could pass for a reason. A city without technical graduates in a year has a private share of zero beside a count of zero.

**SENA enters through its enrolment.** The same source has its students enrolled in every one of the 23 cities and every year from 2003 to 2025. They enter as yearly growth and not as a level, because the total rose about ten times from 2003 to 2015 and then fell by almost half. With the lag of two years, those enrolled in year Y are near their graduation when the figure is used, while the graduates of year Y left two years before. The series belongs to the block of graduates, so the number of combinations does not change, and it is one of the added series: the fits with the inputs of version 03 leave it out. The synthetic panel does not hold it.

**Why building permits.** National series are equal in all the cities, and graduates and the production of the department change once a year, so without permits H5 would have few reasons that differ between cities. Permits are monthly, by municipality, since 2005, and do not come from the labor survey. They cover the 23 areas in the 87 quarters, with three empty quarters, all in Quibdo. Only 10% of their variation is common to the country (`docs/probes/so3_permits_coverage.py`). They were chosen for their coverage and variation, before any look at their relation with employment. An article on the states of the United States uses permits to forecast activity (10.1016/j.jue.2012.07.005); only its title was read.

## Tests shared by E1, E2 and E3

- **Unit.** The difference between two forecasters is averaged over the cities of a quarter, and then over the quarters of a year. Twelve yearly values remain: 2013 to 2019 and 2022 to 2026, the last with three quarters. The 1,081 pairs of city and quarter are not independent cases.
- **Test.** Signs of whole years are exchanged in all 4,096 ways. The bound is the value at which the test stops rejecting. It assumes symmetric yearly differences and independent years. The same test with blocks of two years is shown beside it.
- **Horizon.** Verdicts use one quarter ahead. The measures and tests of E1 and E2 are repeated at four quarters, and the error of E1 also over the path of one to four, as secondary results without a verdict: targets of neighboring years overlap, so the test with blocks of two years is the one to read there.
- **Correction.** Holm over H1, H2 and H5, which share data and inputs. Within H1 and within H2 every condition has to hold, so no further correction is needed.
- **Verdicts.** Supported: the interval meets the criterion after the correction. Partially supported: the criterion is met before the correction only, or with the 47 quarters and not with the 55. Not supported: the interval contradicts it. Inconclusive: any other case.
- **Beside each verdict.** The result with the 55 quarters, by period, and for each of the 5 repetitions. The verdict uses the mean forecast of the 5.

## Experiment [exp:E1] — Base forecasters in 23 cities

- **Claim.** Forecasts that respect the identity cost almost nothing, and stay close to the best statistical reference [claims:1] [claims:2] [claims:3].
- **Variables.** Independent: how employment is forecast (from the identity, or as a third fitted rate). Dependent: absolute error by city and quarter. Controlled: inputs, members, seeds, refits.
- **Comparison.** The version without the sign of growth; the free version, whose employment is fitted with its own sign; the free version corrected to meet the identity; the forecaster fitted city by city; each member alone; and every method compared in the two earlier studies, with three more, listed below.
- **Measures.** Primary: mean absolute error in percentage points, because the three rates share that scale. Secondary: root mean squared error, for large errors; error over the four quarters, for the path.
- **Test.** Exchange of signs on the difference minus its margin, one bound for each condition.

| Method | Family | Comes from | Part in H1 |
|---|---|---|---|
| Persistence | Economic and statistical | Both studies | Condition |
| Seasonal naive | Economic and statistical | Both studies | Condition |
| Local linear model, by city | Economic and statistical | Both studies | Condition |
| SARIMA with lagged participation and employment, by city | Economic and statistical | Both studies | Condition |
| Pooled ridge | Economic and statistical | Both studies | Condition |
| AutoARIMA, by city | Economic and statistical | Added here | Condition |
| AutoETS, by city | Economic and statistical | Added here | Condition |
| Pooled linear panel with city effects | Economic and statistical | Added here | Condition |
| Gradient boosting | Machine learning | Both studies | Described |
| Trees of PTAH alone | Machine learning | Second study | Described |
| TabICLv2, a transformer for tables trained beforehand on synthetic tables | Machine learning, trained beforehand | Second study, exploration | Described |
| Pooled LSTNet | Deep learning | Both studies | Described |
| Transformer of PTAH alone | Deep learning | Second study | Described |
| TSMixer | Deep learning | Second study, exploration | Described |
| Chronos-2, without training here | Deep learning, trained beforehand | Second study, exploration | Described, and ranked apart |
| Network of PSANH alone | Deep learning | First study, control | Described |
| Network of PSANH with the linear part of LSTNet | Deep learning | First study, control | Described |
| PSANH, mean of its network and SARIMA | Hybrid | Both studies | Described |
| LSTNet and SARIMA, ridge and SARIMA, boosting and SARIMA, each a mean | Hybrid | First study, controls | Described |
| PTAH, mean of trees and transformer, with the identity and without the sign of growth | Hybrid | Second study | Described: ablation of the second constraint |
| PTAH with the identity and the sign of growth | Hybrid | Proposed here | The forecaster that is explained |

- **Why eight conditions.** Proposal r09 asks for the best statistical reference. Meeting the margin against each of the eight implies meeting it against the best one, without choosing it after seeing the errors. More conditions make H1 harder to support, not easier.
- **One is proposed, the others are base methods.** No claim is made that it is the best one: the sign of growth was added for what the forecast says about a slowdown, not to lower the error. The table is ordered by error, with the mean rank over the 12 years. The difference of each described method with the proposed forecaster answers one question: how much accuracy is given up by explaining it. It has a two-sided 95% interval by exchange of signs, with Holm over the described methods. If the whole interval of a method is below zero, the paper says that a more accurate forecaster exists and that the reasons are those of the proposed one, not of that one.
- **Adaptation of the methods of the studies.** All are fitted again on the cities with the partition above; no stored forecast is reused. City takes the place of economy, and the five regions that of the group. Each one forecasts unemployment and participation, and employment follows from the identity. For participation, SARIMA takes the other two rates of four quarters before as regressors; the studies had no such model, so this is an extension. Ridge, boosting, LSTNet and the network of PSANH read the eight quarters of the three rates, the flags and the same outside inputs as PTAH, as one value at the origin. SARIMA, the local linear model and persistence read what they read in the studies.
- **Settings.** Those of the published studies: SARIMA (1,0,0)(1,0,0) with season 4, fitted at every origin; ridge penalty from 0.001 to 10, chosen on the validation segment; boosting with 200 iterations, rate 0.05 and 20 cases by leaf; LSTNet and PSANH with 32 channels and 32 units, rate 0.005, decay 0.01 and up to 300 epochs. Each network is a mean of 3 with the seeds of PTAH, in the same 5 repetitions. LSTNet has no lower weight for the pandemic, as published. TSMixer is the compact version of study 2 (32 units, 3 networks), with epochs chosen on the validation segment. TabICLv2 reads the features of the trees, with 4 estimators and the median as forecast.
- **Models trained beforehand.** Cutting the folds by origin does not protect from what a model saw before. TabICLv2 was trained only on synthetic tables, by its authors, so this risk does not apply. Chronos-2 was trained on real series too. Its report lists no labor collection, but it includes the monthly series of the M4 competition, of several domains, and it gives no closing date (https://arxiv.org/html/2510.15821v1) [verified: 2026-12-27]. A leak cannot be excluded or measured here, so Chronos-2 is ranked apart, is never a condition, and uses the weights published on 30 October 2025. Only the 4 quarters from the last of 2025 to the third of 2026 are free of that doubt; they are shown apart, without a test.
- **Ranks.** The methods are also ranked by their error in each city and in each year, with a Friedman test over all of them and Wilcoxon signed-rank tests of the proposed forecaster against each other one, with Holm. It was added on 31 December 2026, after the results were known, and decides no hypothesis.
- **Value of each kind of source.** The proposed forecaster is fitted again with the labor histories alone; with them and the records of the city; with them and the national series; and with the inputs of version 03, that is, without production, prices, expected growth and local structure. Every other method that reads outside inputs is fitted with the inputs of version 03 too, which also leave out the enrolment at SENA. The differences are described. The second study found no established gain from more inputs in 28 economies, so none is expected; the sources are there to give reasons that can be checked.
- **Sensitivity to the graduates of SENA.** It was made with the version without the sign of growth and is kept as it was. PTAH and PSANH are fitted once more with one series added: the graduates of SENA per 1,000 people of working age, divided by the own mean of the city, empty up to 2012 and never filled in. The first training has no value of it, so it is hidden until the refit that ends in 2013. The errors are compared in all the scored quarters. The reasons of PTAH are calculated again and compared from 2016 only, when the three past origins of a case have the series. Both comparisons are described, without a test, and change no verdict. The quarters of 2007 to 2012 cannot show it, so it belongs to the full experiment.
- **Late figures.** Each input already waits for its release date, so no version with later data is needed. Production of the department is the slowest: at the first origin of a year, its last value is for a year that ended fifteen months before the end of that quarter.
- **Error in persons.** For each city, the error of unemployment is also given as persons: the error in points times the labor force of the quarter, over 100. A reader who places services thinks in persons, not in points.
- **Official forecasts.** Banco de la Republica publishes yearly projections of urban unemployment. If dated figures with a clear definition are found, they are set beside the mean of the cities weighted by labor force, for the years they cover, without a test.
- **No seasonal adjustment.** The rates are forecast as published in the city sheet, which is not adjusted. An adjustment uses quarters after the origin to clean those before it, and the identity between the rates would no longer hold exactly.

**Success criterion:** the upper one-sided 95% bound of the extra error of employment is below 0.03 points, and that of unemployment is below 0.10 points against each of the eight economic and statistical references of the table, one quarter ahead.

- **Novelty at stake.** Contribution 1 of the table above: the two constraints together on the rates of the cities, with these sources, and what each one costs there. Monotone models and forecasts tied by an identity are known, each by itself. The free version can contradict the last part. H1 also works as a condition: reasons of a forecast far from simple references would explain little.
- **Why these margins.** 0.10 points of unemployment are one unit of the decimal that DANE publishes, or one person in a thousand of the labor force. 0.03 points of employment are three persons in ten thousand of working age. Both come from the national study and do not change with what the synthetic panel showed.
- **Power.** With the yearly spread of the synthetic panel, the condition on employment is met in 81% of the samples if the true cost is zero, 52% if it is 0.01 and 22% if it is 0.02; with the strictest step of the correction, 61%, 31% and 8% (`docs/probes/so3_h1_power.py`). The condition on unemployment is met in nearly all the samples against six references, in 35% against the pooled ridge and in 43% against the linear panel. The proof of concept repeats the calculation with the spread of 2011 and 2012. On that synthetic panel the cost itself was 0.036, with a bound of 0.056, so H1 may be undecided or refuted.
- **What each verdict implies.** *Supported or partially supported:* E2, E3 and E4 are read as written. *Inconclusive:* they are tested, and each verdict is written as conditional on accepting the cost, with its interval beside it. *Not supported:* they are described, without a verdict, and the correction of Holm covers only the hypotheses that keep one. E5 does not depend on H1.
- **Qualitative analysis.** None for the verdict; the examples of the figure show where the versions part.
- **Discussion.** `comparative`, `ablation`, `cost`.
- **Estimated cost.** The whole study needs about 350,000 seconds of one processor core, about 7 hours on the local computer, and training networks is nearly all of it. That is above the local limit of 20 minutes, so E1 and E3 run on remote graphics cards, as written in *Where the runs happen*.

Report:

- Figure. Eight-quarter window, forecast and outcome in four cities chosen before the run (Bogota, Cucuta, Quibdo and Manizales), last origin of each period, against AutoETS and the free version. Band: spread of the 15 networks and the trees.
- Figure. Training loss of the transformer by epoch, mean and spread over seeds, with its terms apart.

| Version | Employment error | Unemployment error | Participation error | Upper bound, employment | Upper bound, unemployment |
|---|---|---|---|---|---|
| Reference version | | | | | |
| Without the sign of growth (PTAH with the identity) | | | | | |
| Free version | | | | | |
| Inputs of version three of this protocol | | | | | |
| Free version, corrected | | | | | |
| City by city | | | | | |
| Trees alone | | | | | |
| Transformer alone | | | | | |
| Each economic and statistical reference, one row each | | | | | |

| Learned or hybrid method, one row each | Error, 1 quarter | Error, 4 quarters | Error, path | Difference with PTAH, 1 quarter | Interval | Raw p | Adjusted p |
|---|---|---|---|---|---|---|---|
| Gradient boosting to PSANH and its controls | | | | | | | |

The errors of every method are also given at each horizon, by period, and for 2022 to 2026 apart.

| City, one row each | Error, points | Error, persons | Error without the added inputs | Best reference |
|---|---|---|---|---|
| Each of the cities | | | | |

## Experiment [exp:E2] — Margin that dominates the change

- **Claim.** The forecast says whether a change comes from employment or from participation, more often than references that only know the past of the city [claims:4] [claims:5] [claims:11].
- **Variables.** Independent: forecaster or reference. Dependent: dominant margin named correctly. Controlled: same cases, with an observed change of at least 1 point in the sum of both margins.
- **Comparison.** Mean of the city; mean of the city in that quarter of the year; same quarter of the last year; mean of the last four quarters with the season added. The means of the city and of the season leave out 2020 and 2021, as in proposal r09; the references made of recent quarters keep the values that an analyst would have seen.
- **Measures.** Primary: difference in the share of correct margins against each reference. Secondary: the same share for cases of at least 2 points, to see whether noise near zero drives the result.
- **Test.** Exchange of signs for each reference on its own.

**Success criterion:** the lower one-sided 95% bound of the difference is above zero against each of the four references, one quarter ahead.

- **Novelty at stake.** That a forecast of unemployment can also say which margin moves. The strongest reference, with the season added, can contradict it.
- **Power.** Low. With three of the references the simulation accepts H2 in 6% of the samples if the inputs explain 30% of the next movement and in 26% if they explain 60%. H2 will probably be inconclusive. It stays because leaving out the comparison would hide that limit.
- **Qualitative analysis.** None: the measure is a count.
- **Discussion.** `comparative`, `failure-analysis`.
- **Estimated cost.** Minutes on one CPU; it reads the forecasts of E1.

Report:

- Figure. Plane of the two margins, forecast against observed, one panel by period.

| Reference | Share of the forecaster | Share of the reference | Difference | Lower bound | Raw p | Adjusted p |
|---|---|---|---|---|---|---|
| City mean | | | | | | |
| Seasonal mean | | | | | | |
| Same quarter, last year | | | | | | |
| Last four quarters, with season | | | | | | |

## Experiment [exp:E3] — Reasons divided by margin

- **Claim.** Dividing the reasons by margin says more about each margin than one undivided reason, and more than one reason read with opposite signs [claims:6] [claims:7] [claims:8] [claims:9] [claims:10] [claims:12].
- **Variables.** Independent: leading reason of the margin, or leading reason of the undivided forecast. Dependent: agreement of its sign with the observed movement of the margin. Controlled: cases, past origins, and the four blocks that may lead: permits; demand, prices and money; taxes; graduates.
- **Comparison.** Two carry the verdict: the undivided reason; and the leading reason of employment, kept for employment and read with the opposite sign for participation. Two are described: the undivided input divided by margin; and the sign of the forecast margin, which needs no reason.
- **Measures.** Primary: *D1*, the share of agreement of the divided reasons minus that of the undivided one, and *D2*, the same minus that of the reason with opposite signs, each over the cases whose reasons are confirmed. Secondary: share of confirmed cases; share of each block among the leading reasons.
- **Test.** Exchange of signs over years.

**Success criterion:** the lower one-sided 95% bounds of *D1* and *D2* are both above zero. Both have to hold, so H5 enters the correction with the larger of its two probabilities.

- **What a failure says.** If *D1* holds and *D2* does not, one reason with its sign changed is enough and the division is a way to show it, not a finding. If the sign of the forecast margin is right as often as the divided reasons, the paper says that the reasons explain the forecast and add nothing to it. Contribution 2 is limited to the division.

- **Layers of the explanation.** They follow proposal r09, and only the first two carry the test of H5:
  1. *Amount.* Exact Shapley values by margin, over the 128 combinations and the three past origins.
  2. *Sign.* Integrated gradients in the transformer and steps in the trees, on the same two functions. A reason is confirmed when the four signs agree. The amounts are never averaged with the path parts.
  3. *Date.* The last-year part of a block of quarterly series is placed in its four quarters with the path parts, scaled to the Shapley part, as in the second study. It is an approximation, shown for the cases of the figures and those with a report.
  4. *Reliance.* The deletion ratio of the first study: how much the forecast margin moves when its leading block takes the values of the past origins, over the mean for any other block. The needed combinations are already evaluated. The same ratio is given for two blocks.
  5. *Stability.* Mean cosine between the parts of each pair of the 5 repetitions, and share of leading reasons that stay the same with each past origin alone.
  6. *Energy.* The parts are also read as energy, in E7.
- **Missing values in the path.** When a past origin lacks a value that the case has, the straight line between them has no start. That entry takes the value of the case along the whole path, so its path part is zero for that origin, and the Shapley part keeps the change. If this happens in the three origins, the sign is taken as not confirmed. The inflation of the ten cities starts in the last quarter of 2009, which is the earliest past origin of the main test, so this gap touches no reason there; it touches those of the proof of concept. The opposite gap, a series that the case lacks and its past origins have, occurs only in the inflation of Quibdo from 2019 on; there the series is erased from the past origins, as stated under the inputs.
- **Own training.** The reasons compare a case with its past origins. If the forecaster was trained on the outcomes of those origins, part of what it learned there returns as agreement. In a simulation without any signal, this gave *D1* a mean of 0.010, seven times its standard error, and H5 was accepted in 11% of the samples. Leaving those outcomes out of the training brought the mean to 0.000 and the acceptance to 4% (`docs/probes/so3_h5_inputs.py`). The table of lengths in proposal r09 was calculated without this rule; the figures below replace it.
- **Past origins after the pandemic.** With the replacement rule, every scored quarter has three past origins. For the first quarter of 2023 they are the last quarters of 2018, 2017 and 2016. Version 02 left that quarter without any. The reference is then up to six years old, which the simulations below did not include.
- **Horizon.** Reasons are divided one quarter ahead only. Four quarters ahead would need another set of trainings, without the outcomes of the four quarters after each past origin.
- **Same forecaster.** The errors of this training are reported beside those of E1. The reasons of the present use it too.
- **Checks before the test.** The parts add up to each margin and to the forecast with a residual below 1e-8. On the synthetic panel with a known leading input, the method names it.
- **Novelty at stake.** The attribution of a forecast divided by accounting margin. The undivided reason can contradict it. The proposal calls this novelty provisional.
- **Power.** Low to moderate. In 100 simulated samples for each case, with the four blocks that may lead, both conditions hold in 57% if the inputs move the two rates independently and in 26% if they move both alike; with the strictest step of the correction, 38% and 13%. Without any signal, neither false acceptance nor bias was seen: both held in none of the samples, and *D1* and *D2* were 0.003 and -0.002 (`docs/probes/so3_h5_conditions.py`). When the inputs move both rates alike, *D1* is large (0.125) and *D2* small (0.009), so the condition added here removes the case in which version 03 was easiest to accept. The simulated inputs are not the real ones, so these figures compare designs and do not predict a result. On the synthetic panel of version 03, with a signal, the divided reasons were right in 59.9% of the cases, the undivided one in 58.7% (p = 0.165), the one with opposite signs in 54.8% (p = 0.001) and the sign of the forecast margin in 62.8%.
- **Another base method.** The reasons are computed again with the network of PSANH, also fitted for participation, on the same cases. Only two signs can be compared there, one by attribution method. The share of leading reasons that coincide with those of PTAH, and both differences, are described: they show how much of a reason belongs to the base method.
- **Five blocks to read them.** The parts of the series are added into the five blocks of proposal r12: state of the labor market; demand and prices; economic policy; structure and institutions; education. The test keeps the seven groups. The local biplot of the first study is drawn from the parts of the cities, with the arrows of each group of cities starting at its center.
- **Parts inside a block.** The test uses blocks. For the cases shown in figures and those with a city report, each block is divided again among its own series, with the nested rule of the second study, so that a reason can name production, prices or informality and not only their block. It is not done for every case because the block of demand has five series and needs 2,048 combinations by itself.
- **Interpretability analysis.** It is the experiment itself. For the four cities of E1, a figure shows the parts of each block in each margin and which are confirmed. H5 needs those parts to point where the margin moved; the figure illustrates and does not decide.
- **Discussion.** `interpretability`, `comparative`.
- **Estimated cost.** The largest part of the study: most of its network trainings are here. It runs on a remote graphics card, with the authorization of the operator.

Report:

- Figure. Parts by block and margin, last origin of each period, four cities.
- Figure. Attention between the window of the city and each input block in the transformer, same cases.

| Check of the explanation | Employment margin | Participation margin |
|---|---|---|
| Share of confirmed reasons | | |
| Deletion ratio, leading block | | |
| Deletion ratio, two blocks | | |
| Cosine between repetitions | | |
| Same leading block with each past origin | | |

| Comparison | Cases | Agreement, divided | Agreement, other | Difference | Lower bound | Raw p | Adjusted p |
|---|---|---|---|---|---|---|---|
| Undivided reason (verdict) | | | | | | | |
| One reason, opposite signs (verdict) | | | | | | | |
| Same input, divided | | | | | | | |
| Sign of the forecast margin | | | | | | | |

## Experiment [exp:E4] — City reports

- **Claim.** Reports of a city record the movement behind a last-year reason of that city better than the reports of other cities [claims:13].
- **Variables.** Independent: own report or report of another city in the same year. Dependent: agreement of the direction read with the data. Controlled: form, readers, year, input.
- **Protocol.** Reports are listed and counted first. Three language models of different providers fill in the same form, one time each, without tools and without seeing the forecast. The readers, the form and the checks are those of the second study.
- **Readers.** Claude Opus 5.6, GPT-6.3 Astra and Gemini Helium (medium effort). The exact name and the date of each model are stored with every answer.
- **Inputs asked.** Unemployment, employment and participation of the city; informality; building or construction; graduates; production of the department; inflation of the city; and, for description only, national activity, expected growth, taxes and the policy rate. A report states the inflation of its city, not the difference with the country, so the data side uses the inflation of the city.
- **Inputs that count for H3.** Only those that differ between cities. For a national series the own report and the others say the same, and its advantage is zero by construction.
- **Stable.** A movement is stable when it is within the part of its usual change that 0.3 points are for unemployment in the second study. The usual change is the standard deviation of the yearly change of each series from 2007 to 2012, or its first five years. For production and inflation, growth rates themselves, the movement is an acceleration or a slowdown.
- **Form.** For each input: direction (rise, fall, stable or not stated), first and last quarter of the movement, observed or estimated, and one passage copied from the report. The report is given as data, and the model is told to use nothing else.
- **Checks by program.** A passage whose letters and digits are not in the report counts as not stated, and a passage taken from a row of a table is marked. A direction counts only if two of the three readers give it. In 20 decoys the question is about a city that is not the one of the report; any statement there is an error of the reader.
- **Description or cause.** In a second question, asked only about documented passages, each reader says whether the passage names a cause of the movement, which one (demand or activity, prices or energy, migration or labor supply, policy, other) and copies the words. Two of three have to agree. Ten decoys use passages on another city. The share by input is described. Only causes found in reports up to 2012 may be proposed as evidence for the graph of E5, a person accepts them, and this ends before later outcomes are opened.
- **Grades of a reason.** Each last-year reason is confirmed and documented, confirmed only, documented only, or open. The grade joins the four signs of E3 with the reading of the report, and its counts are given by input and by margin.
- **Phase in the report.** When a report states the direction of employment and of participation, the pair is set beside the pair in the data, as a count. The form already asks both, so nothing is added to it.
- **Second document.** Where a regional bulletin of Banco de la Republica covers the same city and year, it is read with the same form. The verdict uses the first report; what the second adds, and where the two disagree, is counted apart. The bulletins need a manual download.
- **Review by a person.** One person, named by the operator, reads 100 documented passages drawn at random with seed 1701 and 12 decoys, without the answers of the models. The sheet shows the city and the year of the report, because the second study left them out and 52 of 100 passages could not be placed. If fewer than 90 of the 100 are right, the verdict of H3 is reported as conditional on the reading.
- **Measures.** Primary: mean advantage of the own report, averaged by city. Secondary: agreement between each pair of readers (kappa); statements in decoys; passages found in the report, by reader; the advantage with each reader alone; share of reasons without a report.
- **Test.** Exchange of signs over cities, one-sided, by year blocks as a check.

**Success criterion:** the lower one-sided 95% bound of the mean advantage is above zero, with usable reports in at least 10 cities and 3 years.

- **If there are fewer reports.** H3 is inconclusive and the count is the result.
- **Novelty at stake.** None by itself: it is a check of documentation. Reports quote the same survey, so it does not validate a reason.
- **Qualitative analysis.** Yes: a table of quotes, one agreement and one contradiction by region, chosen by a random draw.
- **Discussion.** `failure-analysis`, `interpretability`.
- **Estimated cost.** Unmeasured. It depends on the count, and the manual downloads need a person.

| Set | Cities | Years | Usable reports | Mean advantage | Lower bound | Raw p |
|---|---|---|---|---|---|---|
| Regional reports up to 2015 | | | | | | |
| Urban labor reports, recent | | | | | | |

| Input | Reasons | Documented | Documented with a second report | Passages that name a cause | Right for the person |
|---|---|---|---|---|---|
| Each input asked | | | | | |

## Experiment [exp:E5] — Effects of two shocks

- **Claim.** None is tested. The question is how much the payroll cut and the migration from Venezuela changed unemployment, and each of its margins, between a city at the upper quartile of exposure and one at the lower quartile, and which kinds of evidence support each effect [claims:14] [claims:15] [claims:16].
- **Why there is no verdict.** Version 04 tested whether each effect was below 2.7 points, and withdrew that test if the bound with the fixed controls passed 2.9. Calculated on 2007 to 2012, it is 4.3 for the payroll cut and 4.9 for migration (`docs/probes/so3_h4_bound_v07.py` and `so3_h4_bound_v04.py`). The version with fewer controls gives 2.5 and 2.6 and is not used to recover the test, because manufacturing and the coverage of the contributions go together between cities (0.74).
- **Variables.** Independent: dose, with the exposure measured before the shock as instrument. Dependent: change of unemployment, and its two margins. Controlled: the lists below, fixed in proposal r09.
- **Graph.** It is written before the outcomes are examined, in this order:
  1. *Edges.* Each edge has a direction, a date and its evidence: a published estimate, a dated quote, or a law. A language model may propose passages; a person accepts each edge. Edges without evidence stay, marked as assumed. The first part, from the shocks to the margins, is the one of proposal r09, reviewed by three language models and accepted by the operator on 29 December 2026. The second part, from the inputs of the forecaster to the margins, needs evidence for each arrow and is closed by the operator before the reasons of any quarter after 2012 are calculated.
  2. *Controls.* A program lists every path from the exposure to the outcome and says which controls close those that do not pass through the dose. The controls of the regression are the ones it returns, not a choice made after seeing results. The lists below are what the graph of proposal r09 implies when read by hand; if the program returns others, this file is corrected before outcomes after 2012 are opened, never later.
  3. *Implications.* The graph implies that some variables are unrelated once others are fixed. Those that the data of 2007 to 2012 can check are listed and tested, with Holm. With 23 cities, not rejecting one is weak support.
  4. *Doubtful edges.* Each assumed edge is removed or reversed in turn, and the effect is estimated again with the controls of that graph. An effect whose interval changes its reading of zero is reported as dependent on that edge.
  5. *Missing arrows.* Earlier trend of the city, size of its firms, the other tax rules of those years, schooling and age, and the pandemic each enter alone, as a sensitivity. They cannot all be controls with 23 cities.
- **Second estimate, from the forecaster.** PTAH is trained with nothing after the last quarter before the shock, and its forecast stands for what each city would have done without it. The gap to what happened, in each margin, is set against the dose with the instrument, the controls and the test of the main estimate (Ec. 25). It reaches four quarters: the first year of the payroll cut, compared with the main estimate of that same year, and the year after the border closed, only described. What is common to all the cities is not read as an effect. The panel of 2007 to 2012 gives the same calculation at a false date.
- **Contrast of reasons, reports and effects.** It is done after the graph is closed and never changes it. For each arrow of the second part, one card holds the sign expected, the sign and size of the reasons of E3, the cause named by the reports of E4, and the effect, if a shock moves that input. Each column is filled in without seeing the others.
  - *Which reasons enter.* Those with four equal signs and a size above the 95th percentile of the parts in the panel without signal. Agreement of the methods is not enough: in that panel the leading reason was confirmed in 74% of the cases for employment and 68% for participation (`docs/probes/so3_reasons_as_edges.py`).
  - *Measure.* Share of agreement in sign, every arrow with the same weight (Ec. 26), against 9,999 draws, seed 1701, that deal the signs again among the arrows. Description, without a verdict.
  - *Order of the causes.* Shapley values that respect the order of the graph are given in one line, as a sensitivity. They changed the leading reason in 8% of the synthetic cases and 17% of the real ones of 2011 and 2012, and were not closer to the planted truth.
  - *Disagreements.* A strong reason without an arrow is listed as a question for later studies.
  - *Documents.* A report that supported an arrow is not used again to check a reason.
- **A reason is not a cause.** A reason is called causally supported only if its input is one that the shock moves, the signs agree in the same margin, and the interval of the effect excludes zero. If no input meets the first condition, the table is empty and the paper says so.
- **Controls of the payroll cut.** Exposure to migration; share of manufacturing in employment, mean of 2008 to 2010, because 2011 comes after the exposure; mean unemployment rate of 2008 to 2011. The base year is left out of that mean, so that its survey error is not on both sides.
- **Controls of migration.** Exposure to the payroll cut; share of mining in the production of the department, 2013, for the fall of oil prices; the same mean rate.
- **Earlier formality is not a control.** Version 03 listed it. It is the dose of the payroll cut under another name, and as a control it would leave 16% of the dose and multiply the standard error by about 2.6 (`docs/probes/so3_h4_exposure_controls.py`). The limit is stated instead: the effect cannot be told apart from anything else that happened to formal cities.
- **Production, prices and informality after the shock.** They are part of its path and never controls.
- **Instrument.** Payroll: coverage of 2010 for the dose of 2012; both come from different interviews, and their correlation is 0.99 after removing the other exposure. Migration: share of 2013 for the dose of 2019, 0.73.
- **What the design can see.** With the fixed controls, 29% of the variation of the payroll dose and 71% of that of migration are left. The correlation between exposure and dose is then 0.97 and 0.66. An interval leaves zero out in 80% of the samples only for effects of about 3.6 and 3.9 points. The estimate with the other exposure as only control is shown beside the main one, never instead of it.
- **Design.** Payroll: 2012 to 2015, 23 cities. Migration: 2014 to 2019, 22 cities without Cucuta. The exposure of 2013 comes from the migration module of the survey.
- **Measures.** Primary: effect on the unemployment rate between quartiles of the dose. Secondary: both margins, because an effect may cancel in the rate.
- **Test.** Reassignment of the exposures left after the controls, 9,999 draws, seed 1701. The 95% interval holds the values that are not rejected.

**Success criterion:** none is claimed; an effect is named only if its 95% interval leaves zero out and the placebo dates do not.

- **How it is written.** Every effect carries its interval, whether zero is inside, and the largest effect that the interval still allows. If zero is inside, the paper says that 23 cities do not settle the question of the thesis. It does not say that there was no effect.
- **Several kinds of evidence.** For each shock and margin, one card joins the series of the cities, the persons of the survey, laws and records, reports, published studies and, apart, the reasons of the forecast. Each kind is filled in without seeing the others. The card receives one of four grades, with the rule of proposal r09: supported by several kinds; estimate only; documented only; open. A reason of the forecast never counts for the grade. Reports and several studies use the same survey, so they are marked as sharing that source.
- **Order of calculation.** Graph closed by a person; controls from the program; implications tested on 2007 to 2012; known effects recovered on the synthetic panel; placebo dates on 2007 to 2012; then outcomes after 2012, with both estimates; then the cards of each effect; then the contrast with the reasons.
- **Validation.** (1) *Known effects.* Effects of 0, 2 and 4 points are planted in the synthetic panel, 1,000 samples each; the interval has to hold the truth in 93% to 97%. (2) *Placebo dates.* The payroll design with 2009 as false date, three years, and the earlier rate taken from 2007 and 2008, so that no control overlaps the outcome. For migration only one window of five years exists before the shocks, 2007 to 2012; it has no earlier rate to control for, and its result is weak evidence. (3) *Placebo outcome.* Employment in the public sector for the payroll cut, if a person confirms with the law that it was not covered; none has been found for migration. (4) *Omitted cause.* The strength, in units of manufacturing and of the earlier rate, that an unmeasured cause would need to bring the effect of the exposure to zero. (5) *Another estimator.* Synthetic difference in differences between the thirds of cities with most and least exposure. The regression by year after the shock is already a local projection in differences. (6) *Leave one out.* Each region and each city.
- **If a check fails.** A failed placebo removes the causal reading and leaves the description. A failed recovery of known effects stops the estimator from being used. The others are reported beside the effect.
- **Conditions read before the effect.** Changes from 2007 to 2012 against the exposure, placebo dates, and the relation between exposure and dose. If earlier changes follow the exposure, the effect is described without a causal reading.
- **Migration is conditional.** The interval assumes that cities of a region do not share their noise. The rule that checks this is weak.
- **Power.** Low for effects of the published size. Without the seven Caribbean cities migration has no useful limit.
- **Novelty at stake.** The effect read in the same two margins as the forecast, with controls that a graph with evidence decides. The interval of each margin can leave it empty.
- **Qualitative analysis.** Causal graph as a figure, with the type of evidence of each edge, the paths that the controls close, and the doubtful edges.
- **Discussion.** `sensitivity`, `generalization`.
- **Estimated cost.** Minutes on one CPU, and one training of PTAH for each date of the second estimate.

Report:

- Figure. Path of the effect by year in each margin, up to 2026, with the years outside the main window in grey.
- Figure. Causal graph with the kind of evidence of each edge.

| Shock and cities | Effect on the rate | Interval | Employment margin | Participation margin | Relation of exposure and dose | Earlier trend |
|---|---|---|---|---|---|---|
| Payroll, 23 cities | | | | | | |
| Payroll, without Cucuta | | | | | | |
| Migration, without Cucuta | | | | | | |
| Migration, 23 cities | | | | | | |
| Each one without a region | | | | | | |
| Each one, other exposure as only control | | | | | | |
| Each one, synthetic comparison of thirds | | | | | | |
| Each one, against the forecast without the shock, first year | | | | | | |

| Shock and margin | Interval leaves zero out | Placebo dates | Laws and records | Reports | Published studies | Grade | Reason of the forecast, apart |
|---|---|---|---|---|---|---|---|
| Payroll, employment | | | | | | | |
| Payroll, participation | | | | | | | |
| Migration, employment | | | | | | | |
| Migration, participation | | | | | | | |

| Arrow from an input to a margin | Sign expected | Evidence of the arrow | Reasons that enter | Share with that sign | Cause named by reports | Effect, if a shock moves it | Reading |
|---|---|---|---|---|---|---|---|
| Each arrow with a sign | | | | | | | |

## Experiment [exp:E6] — People and tables

- **Claim.** None is tested. The question is whether data on people lower the error, and which groups are behind each observed change [claims:18] [claims:19].
- **Protocol.** Three pieces are added in turn to the reference version: rates of groups by sex, age and education; stratum and other traits through gates; and a model of the table of people that smooths those rates. The table model of a quarter is fitted only with quarters up to it.
- **Rule.** A piece stays if it lowers the mean absolute error of unemployment, one quarter ahead, in the origins of 2013 to 2019. The chosen version is then scored once on 2022 to 2026. A version with the name of the city as its only context is the control.
- **Measures.** Primary: mean absolute error of unemployment. Secondary: log loss of the table model on the next quarter, to compare table models by themselves.
- **Test.** Friedman test over the 7 years of selection, with Holm adjustment of the paired differences, as description. No verdict.

**Success criterion:** none is claimed; the piece is reported as useful only if its error is lower in both spans, 2013 to 2019 and 2022 to 2026.

- **Groups behind a change.** Each observed margin is divided by group into behavior and composition, with intervals from resampling persons within city and quarter, 500 draws, seed 1701.
- **Qualitative analysis.** Projection (UMAP, seed 1701) of the city states and of the categories learned by the transformer for tables, colored by region and period, read on the training span. The map illustrates; its distances are not tested.
- **Discussion.** `ablation`, `cost`.
- **Estimated cost.** The highest of the plan, and unmeasured: about 20 years of survey files, several gigabytes, and one training of each table model by year. It goes to a cloud host if the timing probe confirms more than 20 minutes.

Report:

- Figure. Behavior and composition by group, city and period.
- Figure. Observed and predicted state of persons in the next quarter, as a confusion matrix.

| Version | Error, selection span | Error, later span | Log loss, persons | Hours |
|---|---|---|---|---|
| Reference version | | | | |
| With the name of the city | | | | |
| With group rates | | | | |
| With traits through gates | | | | |
| With table model, trees | | | | |
| With table model, TabNet | | | | |
| With table model, transformer | | | | |
| TabPFN-TS, outside reference | | | | |

## Experiment [exp:E7] — Regions, periods, economic readings, phases and the present

- **Claim.** None is tested. It describes how much of the movement is common, regional or of one city, and stores forecasts that no revision can favor [claims:17].
- **Protocol.** Shares by period, against random groups of cities and against independent noise. Forecasts for the next four quarters with their reasons, from the reference version, stored with an external time stamp before DANE publishes them.
- **Usual and recent.** The rate at each origin is split into the mean of the same quarter in the earlier years of the city, five at least and without 2020 and 2021, and the distance to it. The observed change, the forecast change and their two margins are regressed on both, one and four quarters ahead. The forecaster tells them apart if its slope on the distance is negative and the difference of the two slopes has an interval away from zero. The slope that survey error alone would give is shown beside it.
- **Slowdown.** At the origins of 2022 to 2026, the growth of national activity and of the production of the department is lowered by 0.5, 1, 1.5 and 2 points over the last four quarters, and raised by 2, with the rest as it was; once with the expected growth kept and once with it lowered alike. The response is read by margin, by member and by horizon. Beside it goes the slope of later unemployment on past growth in the cities, given the rate and its last rise, for 2012 to 2019. It is a change in what the forecaster reads, not a scenario of the economy. The sign of the response is imposed in this version, so only its size, its margin and its horizon are read, with the share of forecasts that still move the wrong way and the response of the version without the sign beside it.
- **Phases.** Each city and quarter is placed in the plane of employment and participation, both as distances to the usual state of the city, with the scales of the earlier quarters. The four phases of proposal r09 are counted by period, and the phase of the forecast state is set beside the observed one, against the phase of the last quarter as reference. Two rates with correlated survey error fall on one diagonal by themselves, so the counts that error alone would give are shown.
- **Return, turn and energy.** The pooled step of the plane is fitted to the observed states and to the forecast states, and each matrix is split into its conservative and its dissipative part, as in the first study. A Hamiltonian reading needs two conditions: a positive semidefinite dissipation, and a decay above the 95th percentile of 2,000 walks without return that carry the survey error and pass through the same scales. The first condition alone was met in every simulated sample without return (`docs/probes/so3_phase_power.py`), so it is reported and never decides. The turn is compared with the same walks. With 71 quarters a return of 5% by quarter passes the second condition in 89% of the samples, and with the 24 before the shocks in 17%, if cities do not share their noise; the walks are therefore drawn again with the common part of the data. The fit uses the whole line and each period with at least 16 quarters.
- **Energy of the inputs.** The parts of E3, one quarter ahead, are turned into the energy that each block adds to the distance between the city and its usual state, or takes from it. The sum is exact, with a residual below 1e-8. The figure of each case shows it beside the parts by margin. No new training is needed.
- **Measures.** Share of each part; decay, turn and both eigenvalues of the dissipation; energy by block; slopes and responses with intervals from drawing cities and years again, 2,000 draws, seed 1701; error of the stored forecasts on the first published figure.
- **Test.** Random groups, 9,999 draws, seed 1701, as description.

**Success criterion:** none is claimed; a regional share is named only if it exceeds the 95th percentile of the random groups, and a return to the usual state only if it exceeds that of the walks without return.

- **Qualitative analysis.** Phase plane of the four cities of E1, with observed path, forecast steps and the block with most energy at the last origin of each period. It illustrates and does not decide.
- **Discussion.** `generalization`.
- **Estimated cost.** Minutes on one CPU.

| Period | Common share | Regional share | City share | Random groups | Noise alone |
|---|---|---|---|---|---|
| Before the shocks | | | | | |
| Payroll cut | | | | | |
| Migration | | | | | |
| Pandemic | | | | | |
| Recent | | | | | |

| Reading | Rate | Employment margin | Participation margin | Interval of the difference |
|---|---|---|---|---|
| Observed change on the usual rate | | | | |
| Observed change on the distance | | | | |
| Forecast change on the usual rate | | | | |
| Forecast change on the distance | | | | |
| Response to slower growth, each size | | | | |

| Plane of employment and participation | Decay | Walk without return, 95th percentile | Turn | Smallest eigenvalue of the dissipation | Reading earned |
|---|---|---|---|---|---|
| Observed, whole line | | | | | |
| Forecast, whole line | | | | | |
| Observed, each period | | | | | |

| Block | Energy added, by phase | Energy removed, by phase | Share confirmed |
|---|---|---|---|
| Each block | | | |

## Experiment [exp:E8] — Yearly rises of the minimum wage

- **Claim.** None is tested. The question is whether employment, participation and unemployment change more in the cities where the minimum wage binds more, in the years when the decree raises it more [claims:27] [claims:28].
- **When it was written.** After the results of E1 to E7, and before any outcome was set against a rise. Only the noise of the outcomes, with its rows shuffled, was read to know what the design can see (`docs/probes/so3_wage_power.py`).
- **Variables.** Independent: bite of the year before, times the rise of the decree in percent. Dependent: change of the yearly mean, in the two margins and their sum. Controlled: effects of city and of year.
- **Years.** Changes of 2009 to 2019 and of 2022 to 2025, 15 by 23 cities. 2026 is described apart, as the change of its three quarters against the same three of 2025.
- **Bite.** Legal wage of year y-1 over the 70th percentile of wages of the city in y-1. The panel gives the wage of y over that percentile, so it is multiplied by the wage of y-1 and divided by that of y.
- **Unit of the result.** Points between a city at the upper quartile of the bite and one at the lower quartile, in a mean rise: the mean over the 15 years of the distance between quartiles, times the mean rise of 7.2%. The same unit serves every sensitivity.
- **Test.** The statistic of the equation 28 of the proposal, with 9,999 draws of each kind, seed 1701. The wider interval is reported and the larger probability is used. Holm over the three outcomes.
- **Checks, read before the effect and in this order.**
  1. *Known effects.* Effects of 0, 0.5 and 1 point are planted in shuffled residuals, 1,000 samples with the cities exchanged and 1,000 with the years exchanged, signs included, with 999 draws. The reported interval has to hold the truth in 93% to 97%. Below 93% in an outcome, the estimate of that outcome is shown without naming an effect. Above 97% it is used and called conservative.
  2. *Rise of the following year.* The bite of y-1 times the rise of y+1 enters beside the dose of the year. If its interval leaves zero out in an outcome, the effect of that outcome is described without a causal reading.
- **Sensitivities, all reported.** The bite itself as a control; mean bite of the two years before; rise above the inflation of December of the year before; without 2023, the largest rise of the 15; each year out; each city out; without the Caribbean region; and the sensitivity of the city to the national cycle times the national growth of the year. That sensitivity is the slope of the yearly change of unemployment of the city on the yearly growth of the activity index from 2008 to 2012, so in the first four changes it shares data with the outcome; the same check is given for the changes from 2013 on.
- **What the design can see.** A quartile of the bite in a mean rise is told apart from zero in 80% of the samples when the effect is about 0.34 points of unemployment, by the shuffled residuals.
- **Comparison with the reasons.** It needs the reasons of E3 calculated again with the group of local structure divided into minimum wage and informality. A reason is called causally supported only if the interval of the effect leaves zero out in the same margin, with the same sign. If no interval does, no reason can be supported, and the comparison is reported as such without that calculation.

**Success criterion:** none is claimed; an effect is named only if the reported interval leaves zero out, its probability passes Holm, the rise of the following year does not leave zero out, and the coverage is not below 93%.

- **How it is written.** Every effect carries its interval, whether zero is inside and the largest effect that the interval allows. An effect whose sign changes in a sensitivity is called dependent on it. A null result says that differences above the size that the design can see are unlikely, not that the minimum wage does nothing.
- **If a check fails.** The result is still reported, with the failed check beside it.
- **Limits.** Poor cities have a high bite. The survey changed its frame in 2021. Formality and wages are not studied. The decree may answer the state of the labor market of the year before, which the effects of year absorb only if that state is common to the cities.
- **Novelty at stake.** A shock that repeats, read in the same two margins as the forecast and on one of its inputs.
- **Qualitative analysis.** Slope of the changes on the bite in each year, against the rise of that year; and the accepted graph drawn by level and by period.
- **Discussion.** `sensitivity`, `generalization`.
- **Estimated cost.** Minutes on one CPU.

Report:

- Figure. Slope on the bite by year against the rise of the decree, by margin.
- Figure. Causal graph by level and by period.

| Outcome | Effect | Interval, years dealt | Interval, cities dealt | Probability, Holm | Rise of the following year |
|---|---|---|---|---|---|
| Unemployment | | | | | |
| Employment margin | | | | | |
| Participation margin | | | | | |

| Sensitivity | Unemployment | Employment margin | Participation margin |
|---|---|---|---|
| Each one of the list | | | |

## Significance table of the whole study

| Comparison | Hypothesis | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | Interval | n | alpha |
|---|---|---|---|---|---|---|---|---|---|---|
| Each row of E1 to E4 | | | | | | | | | | |

## Proof of concept

- **Before it.** The methods of the two studies are written, checked against the code of those studies on the same input, and pass the test of the partition.
- **Synthetic panel.** Made with the seven blocks of this version, missing values included, and with planted effects of both shocks. 23 cities and 79 quarters with known margins, one version with a known leading input and one without signal. It checks the identities, the names of the reasons and that a test without signal rarely accepts.
- **Real quarters of 2007 to 2012.** Training up to 2010, forecasts of 2011 and 2012, with the past origins that exist (two in 2011, three in 2012). It gives the time of each step, the yearly spread needed for the power of H1, the placebo dates of E5, the first phase plane, and the examples of every figure. It gives no verdict on the hypotheses.
- **Limit.** 5 hours in total. A step above 20 minutes on the local computer goes to a cloud host.

## Where the runs happen

- **Accounts.** Two Kaggle accounts and one Colab account. A run is never split between them: one Kaggle account takes E1, the other E3, and Colab takes the sensitivity with the graduates of SENA and the reasons of the second base method. Methods without a random part stay on the local computer.
- **Private data.** The panel enters each account as a private dataset, or as a file of the session in Colab. It is never public. The notebook is private too, and carries the code but not the panel. A program accepts the panel only if its hash is the expected one, and the results do not contain it. The remote copies are deleted when the study is over.
- **Rehearsal first.** It uses the synthetic panel. After one epoch without dropout, the parameters of three networks may not differ from those of the processor by more than 0.001; otherwise nothing else runs. It then measures how fast each network trains, with one, two and four processes. If the card does not help, the runs go to the local computer at night.
- **Same comparison, same machine.** The methods compared in one table are trained in one place, and the type of machine is stored with each result.
- **Joint training.** The networks of one fit are trained together on the card, each with the starting values and the order of cases that it has alone. In double precision and without dropout both ways differ by less than 1e-8. With dropout the draws are others, so the results are not the same number by number.
- **Order.** Rehearsal; approval of the proof of concept; only then is the panel after 2012 built, and copied to the accounts. Every launch needs the authorization of the operator.

## Baselines and software

| Baseline | Repository | Venue and year | Why |
|---|---|---|---|
| Seasonal naive, AutoARIMA, AutoETS | https://github.com/Nixtla/statsforecast [verified: 2026-12-26] | PyCon 2022 | Statistical references of H1 |
| Persistence, local linear model, SARIMA with lagged participation and employment, pooled ridge, gradient boosting, PSANH and its controls | https://github.com/amalvarezme/unemployment-forecast [verified: 2026-12-27] | Study 1, manuscript of 2026 | All the methods of the national study, with its own code |
| TabICLv2 | https://github.com/soda-inria/tabicl [verified: 2026-12-27] | ICML 2026 | Table model trained beforehand on synthetic data; BSD license |
| Chronos-2 | https://github.com/amazon-science/chronos-forecasting [verified: 2026-12-27] | arXiv 2025 | Series model trained beforehand; Apache license |
| TSMixer | https://github.com/google-research/google-research/tree/master/tsmixer [verified: 2026-12-27] | TMLR 2023 | Mixing of time and series without attention; the compact version of study 2 is used |
| Pooled LSTNet | https://github.com/laiguokun/LSTNet [verified: 2026-12-27] | SIGIR 2018 | Deep network of both studies; the code of study 1 is used, with its settings |
| PTAH and its two members | https://github.com/amalvarezme/ptah-dlea [verified: 2026-12-27] | Study 2, manuscript of 2026 | Reference version |
| Pooled linear panel with city effects | https://github.com/statsmodels/statsmodels [verified: 2026-12-26] | SciPy 2010 | Shows whether pooling alone is enough |
| Boosted trees | https://github.com/scikit-learn/scikit-learn [verified: 2026-12-26] | JMLR 2011 | Member of the forecaster, alone |
| TimeXer | https://github.com/thuml/TimeXer [verified: 2026-12-26] | NeurIPS 2024 | Family of the other member; its repository shows no license, so the code of the second study is used |
| Temporal Fusion Transformer | https://github.com/google-research/google-research/tree/master/tft [verified: 2026-12-26] | International Journal of Forecasting 2021 | Series with fixed traits through gates |
| TabNet | https://github.com/dreamquark-ai/tabnet [verified: 2026-12-26] | AAAI 2021 | Table model of E6 |
| Transformer for tables | https://github.com/yandex-research/rtdl-revisiting-models [verified: 2026-12-26] | NeurIPS 2021 | Table model of E6 |
| TabPFN-TS | https://github.com/PriorLabs/tabpfn-time-series [verified: 2026-12-26] | NeurIPS workshop 2024 | Outside reference without training; its weights have a separate license |
| Correction to a ratio identity | https://github.com/danigiro/nlcReco [verified: 2026-12-26] | arXiv 2025 | Corrected free version of E1 |

Attributions: exact enumeration, checked against shapiq https://github.com/mmschlk/shapiq [verified: 2026-12-26], and integrated gradients with captum https://github.com/pytorch/captum [verified: 2026-12-26].

## Web evidence

- Expanding windows and seasonal naive as minimum reference for short series: https://pmc.ncbi.nlm.nih.gov/articles/PMC9718476 [verified: 2026-12-26]
- Recent study of unemployment in Canada with trees refitted often and networks less often: https://arxiv.org/pdf/2607.22453 [verified: 2026-12-26]
- Regional unemployment in 198 regions of Europe, trees against regression: https://econpapers.repec.org/RePEc:mol:ecsdps:esdp25101 [verified: 2026-12-26]
- Leaving out the pandemic understates the uncertainty of forecasts, which is why the 55 quarters are shown: https://econpapers.repec.org/RePEc:wly:japmet:v:37:y:2022:i:4:p:688-699 [verified: 2026-12-26]
- Comparison of forecasts in panels with dependent units: https://econpapers.repec.org/RePEc:eee:intfor:v:40:y:2024:i:1:p:202-228 [verified: 2026-12-26]
- TimeXer reports five seeds: https://arxiv.org/html/2402.19072 [verified: 2026-12-26]
- Urban unemployment in Colombia by worker flows, for the 13 cities as a whole: https://www.banrep.gov.co/en/borrador-1073 [verified: 2026-12-26]

- Production by department, yearly from 2005, preliminary for the last years: https://www.dane.gov.co/index.php/estadisticas-por-tema/cuentas-nacionales/cuentas-nacionales-departamentales [verified: 2026-12-28]
- Quarterly activity by department starts in 2015 and puts 12 of the 23 cities in one remaining group: https://www.dane.gov.co/files/operaciones/ITAED/bol-ITAED-IItrim2026.pdf [verified: 2026-12-28]
- Present definition of informality, only from 2021: https://www.dane.gov.co/files/operaciones/GEIH/bol-GEIHEISS-ago-oct2026.pdf [verified: 2026-12-29]
- Minimum wage against the 70th percentile of wages, and its unequal effect on informality in 23 cities: https://www.banrep.gov.co/es/borrador-1023 [verified: 2026-12-29], summary page only
- Determinants of structural unemployment in Colombia, the real minimum wage among them: https://ideas.repec.org/p/bdr/borrec/969.html [verified: 2026-12-29], abstract only
- Vacancies from newspapers in seven cities, 1976 to 2012: https://www.banrep.gov.co/sites/default/files/publicaciones/archivos/be_797.pdf [verified: 2026-12-29]

Two searches found no published out-of-sample evaluation for the 23 cities, and none applied a test of non-inferiority to an economic forecast. Most of these sources were read as abstracts or search extracts.

## Threats to validity

- **Few years.** Twelve yearly values give little power. An inconclusive result is likely for H2 and possible for the others.
- **Revised data.** The survey was spliced and the activity index is revised, so the test is out of sample but not in real time.
- **Short first training.** The first models see 16 target quarters.
- **Shared error.** The last observed state enters the forecast and the outcome. The references of H2 carry the same error, and H5 excludes the labor history as a reason.
- **Permits and graduates describe where they are recorded.** An approved area may never be built, and a graduate may move.
- **Two shocks and few cities.** Oil prices, the border crisis and movements between cities can confound E5.
- **Language models as readers.** They may know the period, and they may be wrong together. The form is filled in without the forecast, passages are checked by program, two readers have to agree and a person reads a sample.
- **A sign that was imposed.** It holds outside the range of growth seen in training because it was asked for there, not because the data show it. It assumes that a slowdown does not raise participation, which could be false in some cities. The size of the response stays small beside the relation published for the country.
- **Same data, second time.** The forecaster changed after the results of the first one were known. The tests with the new one use the same quarters.
- **A regime, not a law.** The relations that the forecaster learned hold for the policies of those years. A reason is not a lever, and the policies of 2020 and 2021 changed some relations. This is a limit of theory that more data would not remove.
- **Department for city.** Production is that of the whole department. For small capitals in large departments it says little about the city.
- **Preliminary production.** Only the present version is available, so the figures are better than those that a forecaster had at the time.
- **Causal evidence with a common source.** Reports, several studies and our estimate read the same household survey, so their agreement is weaker than their number suggests.
- **Agreement that proves little.** The reasons and the graph may agree because both follow the same economic argument, and few arrows carry a sign. The contrast describes; it does not confirm the graph.
- **A usual state that moves.** The mean of the earlier years changes with the city, and a lasting change of level looks like a distance that does not return.
- **Own definition of informality.** It is not the official one and its level will differ from the published figure.

## What was left out

- **Tuning.** Too few cases for a fair inner validation. Only epochs and the ridge penalty are chosen, as in the two studies.
- **Other constraints.** Adding up to a forecast of the total of the cities, a return to the usual state, and signs for graduates, minimum wage, policy rate and taxes were looked at on stored forecasts and left out, for the reasons given in proposal r12. The design of the two members is not changed or searched.
- **iTransformer.** The second study tried it while exploring; TimeXer and TSMixer cover its family here.
- **N-BEATS and N-HiTS.** Their base versions take no outside inputs, so they add little to the statistical references here.
- **Quarterly activity by department.** It starts in 2015 and does not separate 12 of the cities.
- **National production beside the activity index.** The index is its monthly signal; both would say the same twice.
- **Vacancies.** The postings of the Public Employment Service have figures by municipality and month and cover the 23 cities, but one definition holds only from 2016 to the third quarter of 2023. Without 2020 and 2021 their yearly growth has almost no relation with the change of unemployment ($-0.04$ points for 10% more postings [$-0.16$, $0.08$], `docs/probes/so3_vacancies_check.py`).
- **Consumer confidence.** The survey covers five cities.
- **Unemployment insurance and labor law.** National rules, equal in all the cities.
- **The national real minimum wage as its own series.** Its numerator is in the local structure; its deflator, in the inflation of the city.
- **Taxes by regional tax office.** Published by year, and its offices do not match the city areas.
- **Field of study from the survey, and public or private school.** They start late or have gaps. They describe cities in the text.
- **Effects inside a region.** Four to seven cities cannot bound them.
- **Probability of an alert, and the news and document pilot.** Not part of the four hypotheses.

## Reference Sources

### guidance/data-paper/so3-city-panel/so3-city-panel.md

\# Data sheet: panel of 23 Colombian cities, 2007 to 2026

Written on 26 December 2026 from the files of each source; rows on production, prices, expected growth and local structure added on 29 December 2026. It bounds what the experiments may claim.

**Unit.** One city area and one quarter that does not overlap with the next: 23 cities, first quarter of 2007 to third quarter of 2026, 79 quarters.

**Release rule.** The origin of a forecast is the day on which DANE publishes the last month of the quarter, about one month after its end. An input enters only if it was public that day.

| Parameter | Level | Source | Last value usable at the origin |
|---|---|---|---|
| Employment and participation rates, eight quarters | City | DANE household survey, annex of October 2026 (https://www.dane.gov.co/files/operaciones/GEIH/anex-GEIH-oct2026.xlsx) [verified: 2026-12-26] | Origin quarter |
| Building permits, area approved, growth of the last four quarters over the four before | City area, sum of its municipalities | DANE, series by municipality 2005 to 2026 (https://www.dane.gov.co/files/operaciones/ELIC/anex-ELIC-SerieTipoBaseMun-oct2026.xlsx) [verified: 2026-12-26] | Second month of the quarter (September 2026 came out on 13 November) |
| Economic activity index, yearly growth | Country | DANE, ISE 2005 to 2026 (https://www.dane.gov.co/files/operaciones/ISE/anex-ISE-9actividades-oct2026.xlsx) [verified: 2026-12-26] | Second month of the quarter (August 2026 came out on 19 October) |
| Production without mining, yearly growth | Department | DANE, departmental accounts carried back to 1980 (https://www.dane.gov.co/index.php/estadisticas-por-tema/cuentas-nacionales/cuentas-nacionales-departamentales) [verified: 2026-12-29], file opened. Chained volumes do not add up, so growth without mining is total growth less that of mining, weighted by its share in current prices the year before | Year Y from the second quarter of Y+1 (2025 came out on 3 July 2026) |
| Consumer prices, yearly inflation minus the national one | City | DANE, 13 cities before 2009 and the other 10 from January 2009 (https://www.dane.gov.co/index.php/estadisticas-por-tema/precios-y-costos/indice-de-precios-al-consumidor-ipc/ipc-informacion-tecnica) [verified: 2026-12-29]. Before 2017 the yearly figure of each city is in the monthly annexes; later it is compounded from the monthly changes, which differs from the published figure by at most 0.04 points in the years compared, 2018 and 2026. Quibdo ends in December 2018. National index, also the deflator of taxes: https://www.dane.gov.co/files/operaciones/IPC/nov2026/anex-IPC-Indices-nov2026.xlsx [verified: 2026-12-26] | Last month of the quarter |
| Growth expected over the next four quarters | Country | World Economic Outlook of the IMF, spring and autumn releases, file of past forecasts of the IMF to 2022 (https://www.imf.org/external/pubs/ft/weo/data/WEOhistorical.xlsx) [verified: 2026-12-29]; later releases as stored by the second study [pending-verification]. The years are weighted by the quarters of each one that fall in the next four | Last release before the end of the quarter |
| Employed who pay no pension contribution, mean of the year | City | DANE, survey files: 2007 to 2012 used, and the question checked in 2019, 2021 and 2024 [verified: 2026-12-29]; the other years are pending; definition of this study | Year before |
| Legal minimum wage over the 70th percentile of wages in the city | City | Yearly decree, and wages of the survey files. For 2007 to 2012 the legal amount is also the most common wage of each year in the survey [verified: 2026-12-29]; later years are pending | Decree of the quarter; wages of the year before |
| Income tax and value-added tax, real, sum of 12 months | Country | DIAN, monthly 2000 to 2026 (https://www.dian.gov.co/dian/cifras/Paginas/EstadisticasRecaudo.aspx) [verified: 2026-12-26] | Second month of the quarter (October 2026 came out on 30 November) |
| Policy interest rate | Country | Banco de la Republica (https://suameca.banrep.gov.co/estadisticas-economicas/informacionSerie/59/tasas_interes_politica_monetaria) [verified: 2026-12-29], daily, read from the table of the page | Last day of the quarter |
| Graduates by level, field and type of institution, per 1,000 people of working age | City area | Ministry of Education, SNIES (https://snies.mineducacion.gov.co/portal/ESTADISTICAS/Bases-consolidadas/) [verified: 2026-12-26] | Graduates of year Y from the first quarter of Y+2 (those of 2025 came out on 31 July 2026; earlier dates are unknown) |
| Students enrolled in person at SENA, mean of the two semesters, yearly growth in logs | City area | Ministry of Education, SNIES, 2003 to 2025 (https://snies.mineducacion.gov.co/portal/ESTADISTICAS/Bases-consolidadas/) [verified: 2026-12-29], every file opened, no empty cell in the 23 cities | Enrolment of year Y from the first quarter of Y+2, as the graduates |

**Limits.**

- The labor rates of 2010 to 2020 were spliced later to the sample frame of 2021. ISE is revised every time it is published, and only its present version is available. The test is out of sample, not in real time.
- The lags are those seen in 2026. Earlier release dates are assumed equal.
- Permits measure area approved, not built. La Virginia, in the area of Pereira, enters in 2015. Quibdo has three quarters without permits.
- Graduates are counted where the program is offered. Virtual and distance programs are counted apart.
- Every source of the quarters 2007 to 2012 was obtained by 29 December 2026. The panel of those quarters is `datasets/so3-city-panel/panel-2007-2012.csv`, written by the script beside it: 23 cities by 24 quarters.
- The first year lacks the values of the year before, ten cities lack inflation before the last quarter of 2009, and Quibdo lacks it from 2019.
- Technical graduates do not include SENA, which has about half or more of them from 2011. Its enrolment stands for it, and is not the same: its yearly changes follow those of its graduates two years later with a correlation of 0.46 (0.42 without the changes common to all cities).
- SENA enrolment has one figure for both semesters up to 2010, was adjusted by the ministry for 2011 to 2013, more than doubled in 2005, and has no virtual students apart before 2016, so those of earlier years may be counted as in person.
- The terms of DANE ask for a citation and forbid making its data available to others without its written permission. The panel is used for tests and is not made available. By decision of the operator, 29 December 2026, private copies may enter the two Kaggle accounts and the Colab account of the study, never as public data. Every table, figure and text that uses its data carries: "Source: Departamento Administrativo Nacional de Estadística: www.dane.gov.co."
- Outcomes after 2012 have not been examined.

## Changes

**What:** The forecaster of the study is PTAH with the identity and with the sign of growth, as in proposal r12. The version without the sign becomes its ablation. E1, E2, E3, the marks of the reasons in E4, the second estimate of E5 and E7 are calculated again. Five blocks are used to read the reasons, the ranks of the methods are described, and the entry on vacancies is replaced.

**Why:** With slower growth, and expected growth lowered alike, the forecast of the earlier version gave less unemployment and more employment in the recent years, because expected growth fell below every value of the training. The operator decided on 31 December 2026 that the constrained forecaster is the main one, after its rule of adoption was met.

