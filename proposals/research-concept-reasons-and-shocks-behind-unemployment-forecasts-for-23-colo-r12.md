<!-- proposal-workspace:artifact:v1 -->
# Reasons and shocks behind unemployment forecasts for 23 Colombian cities, read in two margins

Map: [the proposal inside the SOTA constellation](research-concept-reasons-and-shocks-behind-unemployment-forecasts-for-23-colo-r12.graph.html).

## Question

How much will unemployment change in each of 23 Colombian cities, through which margin, for which reasons, and do those reasons agree with what a report recorded and with what dated shocks changed?

**Contribution claimed.** One forecaster is proposed, as an extension of the two of the earlier studies of the thesis, and with it what is built on its forecasts:

1. *A forecaster for the cities of Colombia that keeps two economic constraints, fed by several kinds of sources.* It extends PTAH (SO2), from which it takes its two members, trees and an attention network that read every input. The mean of two different models with fixed equal weights was already the form of PSANH (SO1), from which the reading of cycles also comes. What is added is what the forecast has to respect. *Identity:* unemployment, employment and participation agree by construction (Ec. 3). *Sign of growth:* the forecaster is trained so that lower growth, with everything else equal, does not lower forecast unemployment nor raise forecast participation, and so does not raise forecast employment either (Ec. 29 and 30). It is fitted to 23 cities under one partition. The inputs join labor series, administrative records of the city (building permits and graduates), the production of its department and its prices, national series, and two measures of its labor market taken from the survey files: informality, and the minimum wage against local wages. The cost of each constraint and the value of each kind of source are measured out of sample. A table of people is tried apart and carries no hypothesis.
2. *Hybrid reasons, divided by margin.* Shapley values and integrated gradients are computed on two families of models, and a reason is confirmed only when the four signs agree. Each reason says how much acts through employment and how much through participation, and the observed movement of each margin tests whether the division says more than an undivided reason and more than one reason read with opposite signs. The claim is the division. The two attribution methods and their agreement come from the second study. The same parts are also read as energy: which inputs take a city away from its usual state and which bring it back (Ec. 24). That reading is described and carries no hypothesis.
3. *Reasons set against documents.* Reports of each city are read by a fixed form with quotes checked by program, and compared with the reports of other cities.
4. *Effects under a causal graph, in the same margins.* The graph carries cited evidence on each edge and decides the controls before outcomes are examined. The effects of two dated shocks are estimated in the two margins of the reasons, with intervals and without a verdict, once by comparing cities and once against what the forecaster trained before the shock expected. Reasons, reports and effects are then set against the graph, arrow by arrow, without changing it, and each effect is set beside evidence of other kinds under a rule fixed before the outcomes are seen. Every result on migration is shown with and without Cucuta, and the variability of the country is read by region, by city and by period, from 2007 to 2026.

**Inherited.** The confirmation by two attribution methods and two families, and the reading of reports, come from the second study. The cut of time by the origin of the forecast, the phase plane and its split into a conservative and a dissipative part come from the first. New here are the division by margin, the 23 cities with these sources, and the join of reasons, documents and effects.

**Not claimed.** That the forecaster is the most accurate one; that a mean of two models, a monotone model or forecasts tied by an identity are new, each by itself; that a sign that was imposed is evidence that growth moves employment; that more kinds of sources lower the error; that a reason of the forecast is a cause, or that its agreement with the graph makes it one; that reports are independent of the survey they quote; that an effect is zero because it was not detected; that the labor market of a city is a physical system, or that its energy is more than a distance to its usual state; that the results give the national effect of a reform, or the effect in one region; that attributions add information to the forecast they explain, whose own sign is right as often; that a reason is a lever of policy; that the usual rate of a city is its equilibrium rate; that the added inputs lower the error; that coherent forecasting of rates, Shapley values of unemployment forecasts, or the reading of migration in two margins are new.

**One message.** Through which margin, and for which reasons, the unemployment of each city changes. The four hypotheses, the estimated effects, the regions and the people serve it.

**Intended readers.** All of them have to say whether unemployment moves because jobs change or because people enter or leave the search for work. The two cases call for different answers.

| Reader | Decision it supports | What this study gives |
|---|---|---|
| Regional labor observatory or city government | Whether to act on hiring or on the search for work, and in which city first | Forecast by city, its margin, and its reasons with a dated passage when one exists |
| Ministry of Labor and public employment service | Where to place employment services and training | Order of the cities by expected change, with the error in points and in persons |
| Central bank and planning office | How a slowdown would reach the cities, and what is usual or recent in a high rate | Response of the forecast to slower growth, by margin; usual rate of the city and distance to it |

None of these decisions has been tested with the readers. That test is future work.

## Closest work

| Contribution | Closest work | What remains for this study |
|---|---|---|
| 1, constraints | Monotone models, in trees and in networks, by penalty or by design (arXiv:2011.10219; arXiv:2512.17945); the relation between output and unemployment, in 20 advanced economies (10.1111/jmcb.12420), in 115 developing and emerging ones (10.1177/00953997251345146) and in Colombia (10.32468/be.1039) | Both constraints together, on the rates of cities, with their cost in error and what they change in the response to a slowdown measured |
| 1, cities and sources | Colombian labor series held to exact identities, for past data (2508.12514); labor market indicator with several sources for four Colombian cities (10.12804/revistas.urosario.edu.co/economia/a.14392); administrative records of 62 Colombian cities with regression and machine learning (10.12804/revistas.urosario.edu.co/economia/a.10029); reconciliation for rates that are ratios, with unemployment as a case (2510.21249) | Forecasts, not reconstruction or an indicator, for 23 cities, with the cost of the identity and the value of each kind of source measured |
| 2 | Shapley values on unemployment forecasts (10.1007/978-3-030-66891-4_3); proof that Shapley attributions of several outputs are those of each output (2602.22882) | The choice of the two functions that are explained: the margins of the forecast change. The attribution rule and its confirmation by two methods are known (second study) |
| 3 | Reading of public reports to check reasons, for 28 economies (second study); regional economic information from newspapers | Reports of cities, against those of other cities of the same year |
| 4 | Causal graphs built from evidence (10.1093/ije/dyz150); effects of Venezuelan migration on participation and employment in Colombia (10.1177/01979183231162626); forecasts and responses to shocks that add up (10.4419/96973409) | The same two margins for the reasons of a forecast and for the effects of two shocks, with controls decided by the graph |

**How this is stated.** In the searches of 28 December 2026 we found no work that joins these sources to forecast cities and explain the reasons. They were few and most papers were read as abstracts, so the paper writes "we found none", never "the first".

## Economic frame

**A usual rate and a distance to it.** In the theory of unemployment, each labor market has a rate of its own, which depends on its institutions and on the shocks it has gone through (10.1111/1468-0297.00518). The cycle takes the rate away from it, and the return is as fast as jobs are created and destroyed (10.2307/2297896; 10.1162/REST_a_00277). A high rate is structural when it is the usual one, and cyclical when a recession raised it. The two call for different policies.

**Why cities of one country help.** Labor law, the minimum wage and the payroll contributions are the same in the 23 cities. What differs is how much they bind: the share of workers outside the formal rules, and how high the common minimum wage stands against local wages. In a study of 23 Colombian cities, the effect of that relative wage on informality varied between them (Borrador de Economia 1023, Banco de la Republica). For the country, a search model names the real minimum wage among the main explanations of structural unemployment (Borrador de Economia 969). The second study asked for both and had neither as a comparable series for its 28 economies: it used self-employment in place of informality and left the minimum wage out.

**Channels.** The inputs are read in five blocks, by what an economist would look for in them.

| Block | Inputs | Varies between cities |
|---|---|---|
| State of the labor market | Histories of employment and of participation | Yes |
| Demand and prices | National activity; production of the department; growth expected by the IMF; building permits; inflation of the city minus the national one | In part |
| Economic policy | Policy rate; income tax and value-added tax | No |
| Structure and institutions | Informality; minimum wage against the wages of the city | Yes |
| Education | Graduates by level, field and type of institution; enrolment at SENA | Yes |

The reasons are computed for the seven groups of the protocol and then for each series, and the part of a block is the sum of the parts of its series. No forecast is computed again for the blocks.

The name of a city is not a channel. It enters as context and never as a reason.

**The sign of growth.** Output and unemployment move against each other. The relation is strong and fairly stable in most of 20 advanced economies (10.1111/jmcb.12420), it holds as a whole in 115 developing and emerging ones (10.1177/00953997251345146), and in Colombia 1% more GDP goes with 0.45 points less unemployment after sixteen quarters (10.32468/be.1039). It is the only relation between an input and unemployment that is imposed here. For participation the literature gives no single sign, because a slowdown can push people out of the search for work or bring other members of the household into it. The forecaster assumes that the first is not smaller than the second, and this is an assumption of the study.

**What the margins add.** After a recession unemployment can fall because people find jobs or because they stop searching. The rate does not tell the two apart; the margins do. The same question is asked of a slowdown: does the forecast answer through employment or through participation?

**A limit of theory.** The relations that a forecaster learns belong to the policies and institutions of its years, and a change of policy can change them (10.1016/S0167-2231(76)80003-6). Reasons describe a forecast under that regime. They are not levers, whatever number of checks they pass. Only the two dated shocks are read as effects, under a graph and apart from the reasons.

**What is expected of the added inputs.** Not a lower error. In the second study six further series, among them expectations, vacancies and institutions, did not lower the error by an established amount, and institutions did not help to tell a usual high rate from a recent one. Its relations with GDP mostly lost firmness when GDP came one quarter late. The inputs enter because a reason can only name what the forecaster reads.

## Problem

**Central problem.** Mutually inconsistent forecasts of unemployment, employment and participation, with unverified reasons, across 23 Colombian cities.

| Direct cause | Effect |
|---|---|
| DC1. Short and noisy city series weaken models fitted to one city at a time | EF1. City forecasts compare poorly with simple statistical references |
| DC2. Separate forecasts of three rates tied by one identity contradict each other | EF2. The margin that moves unemployment stays hidden from the analyst |
| DC3. Forecast attributions stay detached from city reports and from estimated effects of dated shocks | EF3. Reasons of a model are read as causes of unemployment |

The national study of the thesis supports DC2: free forecasts contradicted the identity by more than 0.05 points in 53% to 71% of the cases. That figure is national; for cities, the three causes are premises that the city forecasts must test. DC1 is tested by a comparison between the pooled forecaster and one fitted to each city.

## Pillars and hypotheses

| Pillar | Hypothesis | What would refute it |
|---|---|---|
| **C1. City forecasts from several kinds of sources, tied by one identity and by the sign of growth** | **H1.** The identity costs less than 0.03 points of MAE in the employment rate against the free version, and the unemployment forecast stays within 0.10 points of the best statistical reference at one quarter (upper one-sided 95% bounds) | The interval of either cost lies above its margin |
| **C2. Reasons by margin, checked and documented** | **H2.** The forecast names the margin that dominates the observed change of a city more often than simple references do, the seasonal ones included, one quarter ahead | The interval of the advantage over one reference lies below zero |
| **C2. Reasons by margin, checked and documented** | **H3.** City reports record the movement behind a last-year reason of their own city better than the reports of other cities of the same year, over the inputs that differ between cities. It is a check of documentation, not of the reason | The interval of the mean advantage lies below zero |
| **C2. Reasons by margin, checked and documented** | **H5.** The leading confirmed reason of each margin gives the direction of its observed movement more often than the leading reason of the undivided forecast, and more often than one reason read with opposite signs in the two margins | The interval of either advantage lies below zero. An advantage supports the division, not the attribution |
| **C3. Effects by margin under a causal graph** | **Estimated quantity, without a verdict (H4 until r07).** Difference in the change of the unemployment rate, and of its two margins, between a city at the upper quartile of the dose and one at the lower quartile, three years after the payroll cut and five years after the start of migration, with its 95% interval, with and without Cucuta | Nothing refutes an estimate. Its causal reading is withdrawn if earlier changes follow the exposure or if a placebo date gives an effect |

**Why four hypotheses and one estimate.** H4 stated that each effect was smaller than 2.7 points. With the controls that the graph requires, the smallest bound that a true zero meets in 80% of the samples is 4.3 points for the payroll cut and 4.9 for migration (`docs/probes/so3_h4_bound_v07.py` and `so3_h4_bound_v04.py`, outcomes of 2007 to 2012). The rule written before that calculation withdraws the test above 2.9. Dropping controls would lower the bound and confuse the payroll cut with being an industrial city. The controls stay and the test goes. The numbers of the other hypotheses do not change.

**Outcomes.** Every hypothesis is read from its interval: supported if the whole interval meets it, partially supported if it is met with the 47 quarters without 2020 and 2021 and not with the 55, or only before the correction for several tests, refuted if the whole interval contradicts it, undecided otherwise. Undecided is not evidence against it.

**The hypotheses with the new forecaster.** The four hypotheses and their limits do not change. They had been tested with PTAH without the sign of growth. The sign was added on 31 December 2026, after those results were known and because of one of them: the forecast answered a slowdown the wrong way. The hypotheses are calculated again with the new forecaster on the same quarters. That is not a second independent test, so the paper gives the results of both versions and says which came first. The sign itself carries no hypothesis: its rules of acceptance were written before it was trained (see *Forecaster*).

**What H1 is for.** It does not say that a forecaster is good or the best. It is the condition for the reading of the rest: reasons of a forecast that is far from simple references, or that contradicts the identity, would explain little. Its verdict therefore has a consequence, fixed now:

- *Supported.* H2, H3 and H5 are read as written.
- *Undecided.* They are tested, and each verdict carries the words "if the cost of the identity is accepted", with that cost beside it.
- *Refuted.* H2, H3 and H5 are described, without a verdict.

The estimated effects do not use the forecaster, so they do not depend on H1.

**Why 0.03 and 0.10.** DANE publishes the rates with one decimal. A cost of 0.10 points of unemployment is one unit of that decimal, or one person in a thousand of the labor force. The cost in employment has to be smaller, because it is paid only to respect an identity that the published rates already meet: 0.03 points are three persons in ten thousand of working age, too few to move the published decimal in most cases. Both limits come from the national study and were not changed after the results on synthetic data.

**Which reference.** The best statistical reference is taken from eight: persistence, seasonal naive, local linear model, SARIMA, pooled ridge, AutoARIMA, AutoETS and a pooled linear panel.

**What H1 already has against it.** In the national study the cost stayed below 0.03 points in the panel of 28 economies, but for Colombia alone the bounds (0.047 and 0.034) did not demonstrate it. The 23 cities give more cases, not independent ones. On the synthetic panel the cost was 0.036 points, with a bound of 0.056, so there the identity did cost more than the limit.

**What H1 can say.** With the yearly spread of the synthetic panel (`docs/probes/so3_h1_power.py`), the condition on employment is met in 81% of the samples if the true cost is zero, in 52% if it is 0.01 and in 22% if it is 0.02. The condition on unemployment is easy against six of the eight references and hard against the pooled ridge and the linear panel (35% and 43%), whose advantage changes much from year to year. H1 can therefore stay undecided even if the identity is nearly free. The proof of concept repeats this with the spread of 2011 and 2012, which is only two years.

**What H2 can say.** On the data of 2007 to 2012, before the shocks, the city mean names the dominant margin of the next quarter in 53% of the cases, the same quarter of the last year in 57%, and the mean of the last four quarters with the season added in 63%. The forecaster has to beat the last one. If its inputs explained 30% of the variance of the next movement, H2 would be accepted in 6% of the samples with the 47 quarters of the test, and with 60% in 26% (simulation without season). H2 will therefore probably stay undecided. It is kept because the comparison is needed to know whether the forecast says more than simple references.

**What the estimated effects can say.** Little about small effects. With the fixed controls, an interval leaves zero out in 80% of the samples only if the true effect is about 3.6 points for the payroll cut or 3.9 for migration. Before the shocks, the rate of a city changed in three years with a standard deviation of 2.9 points. Two controls cause most of the loss:

| Shock | Controls | Dose left | Bound for a true zero | Effect told from zero |
|---|---|---|---|---|
| Payroll cut, 23 cities | Other exposure only | 96% | 2.5 | 2.2 |
| Payroll cut, 23 cities | With manufacturing and the earlier rate | 29% | 4.3 | 3.6 |
| Migration, without Cucuta | Other exposure only | 100% | 2.6 | 2.2 |
| Migration, without Cucuta | With mining and the earlier rate | 71% | 4.9 | 3.9 |

Manufacturing and coverage of the contributions have a correlation of 0.74 between cities, so most of the exposure to the cut cannot be told apart from being an industrial city. The interval is the result. Two sentences always go with it: whether it leaves zero out, and the largest effect that it still allows. The thesis asks the first question; if zero stays inside, the answer is that 23 cities do not settle it, not that there was no effect. The estimate with only the other exposure as control is shown beside it, to make the weight of the controls visible, and is never the main one.

**What H5 can say.** The first condition alone was too easy. When the inputs move the two rates alike, the margins move against each other, and one reason with its sign changed for participation says almost the same as two reasons. In 100 simulated samples for each case (`docs/probes/so3_h5_conditions.py`), with inputs of the size described there:

| Inputs | First condition | Second condition | Both | Both, strictest step of Holm |
|---|---|---|---|---|
| Move the two rates independently | 0.66 | 0.87 | 0.57 | 0.38 |
| Move both rates alike | 0.99 | 0.27 | 0.26 | 0.13 |
| No effect | 0.06 | 0.08 | 0.00 | 0.00 |

H5 is now harder to accept where the division adds little, which is what it should be. The sign of the forecast margin itself is right as often as the divided reason (difference of -0.003), so H5 says nothing in favor of the attribution.

**Cucuta.** It holds 77% of the exposure to migration that is left after the controls, so a result with all the cities is in practice Cucuta against the rest. The effect of migration is read on the 22 other cities, and that of the payroll cut on all 23. Both results, with and without Cucuta, are shown side by side. If the two disagree, the paper says that the conclusion depends on one city.

## Time line: 2007 to 2026

The DANE annex gives the three rates of the 23 cities for 236 moving quarters without gaps, from January to March 2007 to August to October 2026. That is 79 quarters that do not overlap, up to the third quarter of 2026. The whole line is used. Its periods are set by dated events, before the outcomes are examined:

| Period | Quarters | What marks it | Use |
|---|---|---|---|
| 2007 to 2012 | 24 | Before the shocks | First training and design; already examined |
| 2013 to 2015 | 12 | Payroll cut | Forecast test; effect of the payroll cut (2012 to 2015) |
| 2016 to 2019 | 16 | Migration from Venezuela | Forecast test; effect of migration (2014 to 2019) |
| 2020 to 2021 | 8 | Pandemic; new sample frame of the survey | Forecasts shown apart |
| 2022 to third quarter of 2026 | 19 | Recent period | Forecast test; reasons for the present; DNP reports |

**Hypotheses use the whole line; periods describe it.** H1, H2 and H5 are tested once, on the 47 quarters of 2013 to 2026 without 2020 and 2021, and the result with the 55 quarters is shown beside it. H2 and H5 use the change over one quarter; longer horizons are described. One period is too short for a test (`docs/probes/so3_power_by_period.py`, share of samples in which the hypothesis is accepted):

| Quarters of evaluation | 12 | 16 | 19 | 47 | 55 |
|---|---|---|---|---|---|
| H5, inputs move the margins independently | 0.12 | 0.28 | 0.28 | 0.54 | 0.57 |
| H5, inputs move both margins alike | 0.44 | 0.55 | 0.62 | 0.81 | 0.92 |
| H2, inputs explain 30% of the next movement | 0.02 | 0.04 | 0.03 | 0.12 | 0.12 |
| H2, inputs explain 60% of the next movement | 0.04 | 0.10 | 0.08 | 0.34 | 0.40 |

The two rows of H5 use its first condition only and are kept to compare lengths; the acceptance expected now is in the table of H5 above.

These figures of H2 use two references; with the mean of the last four quarters as a third, 0.12 falls to 0.06 and 0.34 to 0.26. H5 was simulated with 48 quarters of training, and the first origins have 24.

**One rule for 2020 and 2021.** The eight quarters are not scored in the main test. They stay in training with a flag and a lower weight, as in SO1. Long averages (the city mean and the seasonal mean of (Ec. 11)) and the past origins of (Ec. 7), (Ec. 9) and (Ec. 12) skip them, and the next earlier year takes their place. References made of recent quarters keep the values that an analyst would have seen. The result without this rule is shown beside it.

Each period reports its errors, its dominant margins, its leading reasons and the shares of (Ec. 17), with intervals and without a verdict. The forecaster is trained again as the origin advances, only with quarters before it.

**Evaluation: time-series cross-validation.** Every accuracy and every reason of the study comes from time-series cross-validation with a forecast origin that moves forward and a training window that grows (10.1016/j.ijforecast.2021.11.001), the scheme of the two earlier studies. A fold belongs to a year $Y$. Its test segment holds the four origins from the last quarter of $Y-1$ to the third quarter of $Y$; its validation segment, the same four origins one year earlier with targets dated before $Y$; its training segment, the windows before them with targets dated before $Y-1$. What has to be chosen is chosen on the validation segment, the model is then fitted again on every target dated before $Y$, and it forecasts the test segment one to four quarters ahead. There are 14 folds, from 2013 to 2026, and 12 are scored. Folds are never cut by the year of the target: in a first version of the national study that cut let models see, from two quarters ahead, outcomes later than their origin. The protocol lists each place where the future could enter and what closes it.

**The present.** The last origin uses the last quarter published when the protocol is frozen. Its forecasts for the next four quarters, with their reasons, are dated and stored before DANE publishes those quarters, so they are the only forecasts of the study that no revision can favor. Only complete quarters published before the cutoff are used, the file receives an external time stamp, and the score uses the first figure that DANE publishes.

**Shocks after 2019.** The estimated effects keep their windows. Two extensions are shown without a hypothesis:

- *Paths to 2026.* The effect of each shock is also drawn for every later year. The payroll path overlaps the main years of migration from 2016, and both mix with the pandemic and later policy after 2019. It describes how exposed cities evolved and is not read as an effect of the shock.
- *Pandemic.* The exposure is the share of employment in accommodation, arts and other services in 2019. It goes from 14% to 23%, with 2.3 points between quartiles. A true zero could be bounded at 2.2 points after one year and at 3.2 after two (`docs/probes/so3_pandemic_exposure.py`), if the noise were that of 2007 to 2012. Only the change from 2019 to 2020 is therefore estimated. A published study attributes about a quarter of the national job loss of February to April 2020 to sector restrictions, and the rest to the disease and other factors (10.1111/caje.12549). Exposure by sector therefore covers only a part, and the reading stays exploratory.

The decree of each year moves the minimum wage in all the cities on the same day, and local wages say how much it binds; this is how the rise of 23% in 2026 enters the forecasts. That rise and the earthquake of 10 August 2026, which damaged Cali, Pereira, Manizales, Armenia and Quibdo, are marked on the line but not estimated: there are three quarters after the first, and less than one after the second. DANE adjusted its weights for the homes lost in August.

**Limits of the long line.** DANE spliced the series of 2010 to 2020 to the sample frame introduced in 2021, so the past was revised with information that no forecaster had at the time. The test is out of sample, but not in real time. Movements between 2020 and 2022 can carry part of the change of frame. The activity shares by city start in 2015. The macroeconomic inputs of the national study end in December 2023 and must be extended to 2026, or the recent period cannot use them. Production by department is yearly, preliminary for the last years, and published five to six months after the year ends. Ten of the cities have a price index only since 2009, so their inflation starts in the last quarter of 2009. The present official definition of informality exists only from 2021, so one definition of our own is calculated for the whole line from the survey files.

**Already seen.** While the sources were checked, two press figures on 2026 were read: the unemployment rate of the 13 cities in August and that of Cali from June to August. No choice of the design uses them.

## People behind the rates

A city rate is a mean over people. The two earlier studies used rates of the young, of people with low education and of the long-term unemployed. This study adds who those people are.

| Characteristic | Years available for the 23 cities | Use |
|---|---|---|
| Sex; age in three groups | Whole line expected; checked for 2012, 2021, 2024 and 2026 | Groups of (Ec. 18) |
| Education: below upper secondary, upper secondary, technical, university, postgraduate | Whole line expected, with a change of question in 2022; checked for the same years | Groups of (Ec. 18), joined to two levels with sex and age |
| Stratum of the home | In the files of 2012 and 2024; other years to be checked | Context of the city. It classifies the home for public tariffs, not the income of the person |
| Head of household, children at home, place of birth | To be checked by year | Context of the city |
| Field of study (engineering, health, arts and others) and field of the postgraduate degree | 2022 to 2026 | Recent period only |
| Graduates by municipality, field, level and sex (Ministry of Education) | 2001 to 2025, yearly; files of 2018 and 2024 opened | Field of study for the long line |
| Public or private institution, technical degree to doctorate | Graduates by municipality, level and field, 2001 to 2025; files of 2018 and 2024 opened | Context of the city, by level |
| Public or private school | School leavers by municipality in the state exam, 2010 to 2019 and 2022, with gaps; list of schools, 2015 to 2025 | Context of the city |
| Public or private institution of current students | In the survey files of 2012 and 2024; other years to be checked | Description of students, for the 23 cities together |
| Occupation and activity | Whole line, with changes of classification | Structure of employment, always from earlier quarters. They are known only for people who work or worked, so they would reveal the outcome |

**What the survey can hold** (`docs/probes/so3_groups_2012.py`, `so3_field_counts.py`):

- *Shares of sex and age hardly move.* Within 2012 the share of a group moves by 0.2 points or less from quarter to quarter in a city, less than its survey error of about 1. The weights of the survey are fitted to population projections, so this does not prove that composition is stable. Shares of education move as much as their error. They describe a city; they do not say why its rate changes this quarter.
- *Behavior moves the rates.* From the first to the last quarter of 2012, the change of employment due to the shares of 12 groups was 0.2 points, and the one due to the rates inside the groups 2.0. For participation, 0.3 and 1.4. Season and survey error are included.
- *Fields are thin.* In one month of 2024 a typical city has 129 respondents with a university degree or more in business and law, 59 in engineering, industry and construction, 36 in health, 22 in arts and humanities and 5 in agriculture. Only a few of them are unemployed, so an unemployment rate by field and city cannot be published. Fields are read by region or for the 23 cities together.

- *Public or private is known only for students.* In May 2024, all 5,555 respondents aged 15 or over who were studying in the 23 cities answered the question, and none of the other 32,400 did (`docs/probes/so3_institution_counts.py`). The survey does not say where a worker studied, so no unemployment rate of graduates of public or private institutions can be computed from it.

**Public or private.** Each city receives the private share of its graduates by level, and of its school leavers, always from earlier years. Cities differ much more in it than one city does over time: in 2024, 6% of the university graduates of Riohacha came from private institutions, 50% in the median city and 85% in Bogota (`docs/probes/so3_graduates_by_sector.py`). Three limits follow. The share also stands for the size and income of the city, so its reason is never read as an effect of the type of institution. Graduates move, so it measures who is trained in a city, not who stays. And the public training service SENA gave 68% of the public technological degrees in 2024, so it is shown apart.

**Two levels.** The table of people and the series of the cities have different sizes: about 480,000 interviews a year, and 79 quarters for each of 23 cities. They are modeled apart and joined.

1. *Table.* A model of the state of each person (employed, unemployed, out of the labor force) from the characteristics, the city and the quarter gives the smoothed rates of each group. The rates of a quarter come from a model fitted only with quarters up to that one, in training too, so no later information enters. Candidates: boosted trees, TabNet (1908.07442) and a transformer for tables (2106.11959), with an embedding for each category.
2. *Series.* The smoothed rates enter PTAH as further series, next to the histories of the city. Characteristics that hardly change enter through gates, as in the Temporal Fusion Transformer (1912.09363). The recurrent core and the seasonal levels of PSANH (SO1) are a variant of the attention member.
3. *Forecast.* It stays the one of (Ec. 2) and (Ec. 3), for the whole city. The groups are inputs; they are not forecast one by one, and their smoothed rates do not add up exactly to the published rate.

**One version carries the hypotheses.** It is fixed before any test and called the reference version: the histories of employment and participation of the city, the context of SO2, and the channels of the economic frame: demand, prices and money; construction; taxes; local structure; and graduates by level, field and type of institution. The local structure comes from the labor survey, one year late, so it is an input but never the leading reason in H5. H1, H2 and H5 are tested on it, on the 47 quarters, whatever happens with the other versions. Since this revision the reference version keeps the sign of growth (Ec. 29).

**What is compared, without a verdict.** This comparison was made before the sign of growth was added, with the version without it, and is not repeated: it asks what data on people add, not which forecaster is used. Three pieces are added in turn to that version: the rates of groups; the context of people through gates; and the table model, with trees, TabNet and the transformer. A piece stays if it lowers the mean absolute error of unemployment one quarter ahead, over the 23 cities, in the origins of 2013 to 2019. The version chosen is reported on the origins of 2022 to 2026 only. If it also carried the hypotheses, a test at 5% would accept an advantage that does not exist in 10% to 20% of the samples, because 28 of its 47 quarters had served to choose it (`docs/probes/so3_selection_check.py`). A version that receives only the name of the city shows whether the context adds more than an identifier. Fields of study from the survey start in 2022, so this rule cannot judge them and they are only described. A single model that reads the table and the series together, such as TabPFN-TS (2501.02945), is an outside reference.

**What is expected.** Not a large gain. In SO2, total unemployment alone forecast about as well as six inputs, and trees usually match or beat networks on tables of about 10,000 rows (2207.08815); ours is larger, so the comparison is open. The reason to add people is to say through whom a margin moves. No hypothesis is added, because 23 cities would not decide it.

**What is left out.** Gender identity and sexual orientation, asked in recent years: few respondents and sensitive data. Sex is the sex at birth that the survey records.

## Mathematics

### One identity

For city $c$ and quarter $t$, let $e_{c,t}$ and $p_{c,t}$ be the employed and the active population as percentages of the working-age population. The unemployment rate is a function of both,

$$
u_{c,t}=100\left(1-\frac{e_{c,t}}{p_{c,t}}\right),\qquad e_{c,t}=p_{c,t}\left(1-\frac{u_{c,t}}{100}\right).
\tag{1}
$$

### Forecaster

**Methods compared.** Every method compared in the two earlier studies is fitted on the cities, with others. They cover four families: economic and statistical; machine learning; deep learning; and hybrid, among them PSANH (SO1) and PTAH (SO2). TabICLv2 and Chronos-2, trained beforehand by others, are included too; Chronos-2 is ranked apart, because it saw real series whose dates are not stated. The protocol lists them and their roles.

**Where the proposed one comes from.** (Ec. 10) needs two members of different families that read every input. PTAH, the hybrid of trees and attention of SO2, meets this, and it was chosen before any error was seen. In PSANH the SARIMA member reads no outside input; its network serves as a check of how much a reason depends on the forecaster. If another method has a clearly lower error, the paper says so.

The forecaster is trained on the 23 cities at once. For $m\in\{u,p\}$, horizon $h$, inputs $\mathbf z_{c,t}$ and context $\mathbf k_{c,t}$,

$$
\hat m_{c,t+h}=m_{c,t}+\tfrac12\left[g^{\mathrm{tree}}_{m,h}(\mathbf z_{c,t},\mathbf k_{c,t})+g^{\mathrm{att}}_{m,h}(\mathbf z_{c,t},\mathbf k_{c,t})\right].
\tag{2}
$$

**First constraint: the identity.** Employment is not fitted. It follows from the other two rates,

$$
\hat e_{c,t+h}=\hat p_{c,t+h}\left(1-\frac{\hat u_{c,t+h}}{100}\right).
\tag{3}
$$

The two members are averaged before (Ec. 3) is applied. Averaging three coherent rates of each member would break the identity again, because it is not linear.

**Second constraint: the sign of growth.** Let $\mathcal I$ be the three inputs of growth, namely the yearly growth of national activity, that of the production of the department and the growth expected by the IMF. For $\boldsymbol\delta\in\mathbb R^{3}_{\ge 0}$, in points, let $\mathbf z\ominus\boldsymbol\delta$ be the inputs $\mathbf z$ with each series of $\mathcal I$ lowered by its entry of $\boldsymbol\delta$ and every other one as it was. With $\sigma_{u}=-1$ and $\sigma_{p}=+1$, each member $r\in\{\mathrm{tree},\mathrm{att}\}$ is asked to meet

$$
\sigma_{m}\left[g^{r}_{m,h}(\mathbf z\ominus\boldsymbol\delta,\mathbf k)-g^{r}_{m,h}(\mathbf z,\mathbf k)\right]\le 0\qquad\text{for every }\boldsymbol\delta\ge 0 .
\tag{29}
$$

Lower growth then moves forecast unemployment up or leaves it, and forecast participation down or leaves it. The mean of (Ec. 2) keeps both signs. By (Ec. 3), and with $0\le\hat u\le 100$, forecast employment moves down or stays too. The sign of employment is therefore a result of the two constraints together and is not imposed apart.

*Trees.* A split on a series of $\mathcal I$ is accepted only if it keeps the order of (Ec. 29), and the values of the leaves are bounded in the same way. The loss is the absolute error, for which the library sets the values of the leaves again after the tree has grown, so a small movement of the wrong sign can remain. It is measured.

*Network.* A penalty is added to the loss of the training. For the cases $\mathcal B$ of a batch, with $\mathbf z^{0}_{b}$ the inputs of case $b$ after a common lowering of the three series and $\boldsymbol\delta_{b}$ a further one, both drawn at random,

$$
\mathcal L_{m}=\mathcal L^{\mathrm{fit}}_{m}+\frac{\lambda}{4\,|\mathcal B|}\sum_{b\in\mathcal B}\sum_{h=1}^{4}\max\left\{0,\;\frac{\sigma_{m}}{\varsigma_{b}}\left[g^{\mathrm{att}}_{m,h}(\mathbf z^{0}_{b}\ominus\boldsymbol\delta_{b},\mathbf k_{b})-g^{\mathrm{att}}_{m,h}(\mathbf z^{0}_{b},\mathbf k_{b})\right]\right\},\qquad \lambda=5,
\tag{30}
$$

where $\varsigma_{b}$ is the usual size of a change of that rate in the city, the unit in which the network is trained. Only movements of the wrong sign add to the loss. The common lowering goes from 0 to 3 points in half of the cases and the further one from 0 to 4, so the sign is also asked for growth lower than any seen in training. That is where it was missing: in most origins from 2022 to 2026, a slowdown of 2 points takes expected growth below every value of the training. A penalty makes the sign likely and does not prove it, so the share of forecasts that move the wrong way is reported. The value of $\lambda$ was fixed and not searched.

**When it was adopted, and by which rule.** Without the sign, a slowdown of 2 points that also lowers expected growth moved the wrong way 13.5% of the forecasts of unemployment and 22.9% of those of employment, by more than 0.05 points (one repetition). The rule was written before the new training (`docs/SO3-SIGNED-GROWTH-RULES.md`): fewer than 5% of wrong movements; one quarter ahead, an extra error with an upper bound below 0.10 points in unemployment and 0.03 in employment; at two to four quarters, no more than 0.10 points of extra error in unemployment. The version of this proposal met the three. Another version, which fitted unemployment and employment with their signs and left participation free, had been written as the main one and failed the second condition (bound 0.049 in employment), so it was not adopted. The one adopted assumes more about participation, and the paper says so.

**Constraints considered and left out.** Looked at after the results, on the forecasts already stored, as exploration.

| Constraint | What was found | Decision |
|---|---|---|
| The cities add up to a forecast of their total | No clear gain at any horizon; one quarter ahead the error of unemployment grows by 0.06 points [0.01, 0.12] | Left out |
| Return to the usual state, the dissipation of SO1 | The forecast already returns as the data do: at four quarters, $-0.11$ points for each point of distance, against $-0.13$ observed | Not needed; it is read, not imposed |
| Sign of the graduates on participation | The data do not show the expected sign | Left out |
| Sign of the minimum wage on unemployment | Employment and participation both fall with it, and its estimated effect on unemployment is not told from zero (Ec. 27) | Left out |
| Signs of the policy rate and of taxes | National series: what they do cannot be told from what else happened in those years | Left out |

A sign without support would make the reasons repeat an assumption of the study instead of showing what the forecaster learned.

**Comparisons of H1.** Each rate is fitted on its own. The free version adds $\hat e$ as a third fitted rate, with the same inputs, members, settings and sign of growth ($\sigma_e=+1$), and keeps $\hat u$ and $\hat p$. The two versions can therefore differ only in employment, and that is where the cost is measured. Three more versions are reported without a hypothesis: the forecaster without the sign of growth, which is PTAH with the identity and measures what the second constraint costs; the free forecasts corrected afterwards to meet the identity (2510.21249), and the same forecaster fitted to one city at a time.

The histories of employment and participation are inputs; the history of unemployment is derived from them by (Ec. 1) and is not a separate input. If it were, replacing one input at a time would build labor markets that cannot exist. For the same reason, the rates of the groups are never replaced alone: the employment rates of the groups form one input with the history of employment, and their participation rates one with the history of participation.

### Two margins

Let $s=(e,p)$ be the state of a labor market. Between a state $a$ and a state $b$, the change of unemployment has an employment margin and a participation margin,

$$
M^{e}(a,b)=-100\,\frac12\left(\frac1{p_a}+\frac1{p_b}\right)(e_b-e_a),\qquad
M^{p}(a,b)=-100\,\frac{e_a+e_b}{2}\left(\frac1{p_b}-\frac1{p_a}\right),
\tag{4}
$$

and they add up to it exactly,

$$
u_b-u_a=M^{e}(a,b)+M^{p}(a,b).
\tag{5}
$$

This is the usual division of a change into two factors, with the mean of the two orders. It is needed because "unemployment rose" has two opposite readings: jobs were lost, or people started to search. The accounting answer applies (Ec. 5) to the observed states of a city four quarters apart.

### Reasons by margin

The forecast states a change, from the last observed state $s_{c,t}$ to the forecast state $\hat s_{c,t+h}$. Its two margins are functions of the inputs,

$$
F^{q}(\mathbf z)=M^{q}\bigl(s_{c,t}(\mathbf z),\,\hat s_{c,t+h}(\mathbf z)\bigr),\qquad q\in\{e,p\},\qquad F^{e}+F^{p}=\hat u_{c,t+h}-u_{c,t},
\tag{6}
$$

where the last observed state is itself read from the inputs. The parts are exact Shapley values of these two functions. For a past origin $r$ of the same quarter of the year, let $\mathbf z_r(S)$ take the values of the case for the inputs in $S$ and those of $r$ for the others. With $J$ inputs, $R$ past origins and $w(S)=|S|!\,(J-1-|S|)!/J!$, the part of input $j$ through margin $q$ is

$$
\phi^{q}_{j}=\frac1R\sum_{r=1}^{R}\ \sum_{S\subseteq\{1,\dots,J\}\setminus\{j\}}w(S)\Bigl[F^{q}\bigl(\mathbf z_r(S\cup\{j\})\bigr)-F^{q}\bigl(\mathbf z_r(S)\bigr)\Bigr].
\tag{7}
$$

With $b^{q}$ the mean of $F^{q}$ over the past origins, two sums hold at once: over inputs for each margin, and over margins for each input,

$$
F^{q}=b^{q}+\sum_{j=1}^{J}\phi^{q}_{j},\qquad \phi_j=\phi^{e}_j+\phi^{p}_j,
\tag{8}
$$

where $\phi_j$ is the Shapley part of input $j$ in the forecast change of unemployment, the quantity of SO2. The groups of inputs, and the pieces for level, last year and older changes, enter as in SO2.

Integrated gradients check the sign on the same two functions. Along the straight line $\mathbf z_r(\alpha)$ from the origin $r$ to the case, with $E_j$ the entries of input $j$,

$$
\psi^{q}_{j}=\frac1R\sum_{r=1}^{R}\sum_{i\in E_j}\bigl(z_i-z^{(r)}_i\bigr)\int_0^1\frac{\partial F^{q}}{\partial z_i}\bigl(\mathbf z_r(\alpha)\bigr)\,d\alpha .
\tag{9}
$$

For the trees, which have no gradient, the line is walked in steps, as in SO2, and the sum is approximate. A reason is confirmed in margin $q$ when both methods give it one sign in both members, each member with its own state,

$$
\operatorname{sign}\phi^{q,\mathrm{tree}}_{j}=\operatorname{sign}\phi^{q,\mathrm{att}}_{j}=\operatorname{sign}\psi^{q,\mathrm{tree}}_{j}=\operatorname{sign}\psi^{q,\mathrm{att}}_{j}.
\tag{10}
$$

The parts of unemployment are the mean of the parts of the two members. The margins are not, since the identity is not linear, so the amounts shown come from the averaged forecaster and the members only supply signs.

**H2: the margin of the change.** Let $q^{*}(a,b)$ be the margin of larger absolute value between two states. For a forecaster $f$, over the cases $\mathcal C$ whose observed change is not trivial, $|M^{e}|+|M^{p}|\geq\delta$, the share of margins named correctly is

$$
A(f)=\operatorname{mean}_{(c,t)\in\mathcal C}\,\mathbf 1\bigl[q^{*}(s_{c,t},\hat s^{f}_{c,t+h})=q^{*}(s_{c,t},s_{c,t+h})\bigr],\qquad H=A(\text{PTAH})-\max_{b\in\mathcal B}A(b),
\tag{11}
$$

where the references $\mathcal B$ forecast the past mean of the city, its past mean in that quarter of the year, its state in the same quarter of the last year, and the mean of its last four quarters with the season added. H2 states that $H>0$, with intervals over blocks of quarters and each reference beaten on its own. The references are needed for two reasons. The forecast change and the observed change start from the same measured state, so an error in it moves both; and a forecaster that only knows the season would beat the plain mean. A comparison that only exchanges cities favors a forecaster with no skill by 0.12 (`docs/probes/so3_h2_noise_check.py`).

**H5: the reasons by margin.** Let $j^{q}$ be the input with the largest $|\phi^{q}_{j}|$ and $j^{*}$ the one with the largest $|\phi_{j}|$, both among inputs that do not come from the labor survey, which would share the error of the observed states. Let $\tilde M^{q}$ be the observed margin minus its mean over the same past origins, and let $\varsigma^{e}=1$ and $\varsigma^{p}=-1$. Over the cases $\mathcal K_1$ whose reasons $j^{q}$ and $j^{*}$ are confirmed by the rule of (Ec. 10), and the cases $\mathcal K_2$ in which $j^{e}$ is confirmed as well,

$$
\begin{aligned}
D_1&=\operatorname{mean}_{(c,t,q)\in\mathcal K_1}\Bigl(\mathbf 1\bigl[\operatorname{sign}\phi^{q}_{j^{q}}=\operatorname{sign}\tilde M^{q}_{c,t}\bigr]-\mathbf 1\bigl[\operatorname{sign}\phi_{j^{*}}=\operatorname{sign}\tilde M^{q}_{c,t}\bigr]\Bigr),\\
D_2&=\operatorname{mean}_{(c,t,q)\in\mathcal K_2}\Bigl(\mathbf 1\bigl[\operatorname{sign}\phi^{q}_{j^{q}}=\operatorname{sign}\tilde M^{q}_{c,t}\bigr]-\mathbf 1\bigl[\varsigma^{q}\operatorname{sign}\phi^{e}_{j^{e}}=\operatorname{sign}\tilde M^{q}_{c,t}\bigr]\Bigr).
\end{aligned}
\tag{12}
$$

H5 states that $D_1>0$ and $D_2>0$. The first compares with the undivided reason, which gives one sign for two margins that are usually opposed and so tends to be right in one of them. The second compares with the cheapest way to repair that: keep the leading reason of employment and change its sign for participation. If the second fails, two reasons say no more than one, and the paper says so. Neither shows that the attribution adds to the forecast: in simulations the sign of the forecast margin itself, $F^{q}-b^{q}$, is right as often as the leading reason. That share is reported beside both, and so is the share for the input $j^{*}$ divided by margin, which separates choosing another input from dividing the same one. The rates of groups of people belong to the labor history, and informality and relative wages come from the same interviews as the past states, so none of them may lead. In the national study the macroeconomic series gave no consistent gain, so H5 may well fail.

### The explanation, layer by layer

Each layer answers one question and says what it cannot answer. None changes the forecast, and no layer is averaged with another.

| Layer | Question | Computed with | Comes from | What it cannot say |
|---|---|---|---|---|
| Amount | How much does each input move each margin? | Exact Shapley values, (Ec. 7) and (Ec. 8) | SO2, divided here by margin | Whether the forecast is right |
| Sign | Does another route, and another family of models, give the same direction? | Integrated gradients and steps, (Ec. 9) and (Ec. 10) | SO2 | The true effect of the input |
| Date | In which quarters of the last year? | Path parts, scaled to the Shapley part, as in SO2 | SO2 | An exact date: it is an approximation |
| Reliance | Does the forecast move most when its first input is taken away? | Deletion ratio on the combinations already evaluated | SO1 | Independent proof: it uses the same replacement |
| Attention | Which series does the network look at? | Its attention weights, by city | SO2 | A reason: a weight has no sign and no unit |
| Energy | Does the input take the city away from its usual state or back to it? | (Ec. 22) to (Ec. 24) | SO1, joined here to the reasons | Whether the usual state is an equilibrium |
| Document | Did a report of the city record the movement? | (Ec. 13) | SO2, by city here | Whether the size or the sign of the part is right |
| Effect | Did a dated shock move that margin? | (Ec. 14) to (Ec. 16), and (Ec. 25) | New here | That a reason is a cause |
| Contrast | Does the reason have the sign that the graph expected? | (Ec. 26) | New here | That the arrow is true |

### Phases and energy

**Phases.** Let $\bar s_{c,t}=(\bar e_{c,t},\bar p_{c,t})$ be the usual state of the city: the mean of the same quarter in its earlier years, five at least and without 2020 and 2021, as in (Ec. 20). Let $\mathbf D$ hold on its diagonal the standard deviations of both distances over the earlier origins. The position of the city and its energy are

$$
\mathbf x_{c,t}=\mathbf D^{-1}\bigl(s_{c,t}-\bar s_{c,t}\bigr),\qquad H_{c,t}=\tfrac12\lVert\mathbf x_{c,t}\rVert^{2}.
\tag{22}
$$

The signs of $\mathbf x_{c,t}$ name four phases, which the unemployment rate alone mixes:

| Employment, against usual | Participation, against usual | Phase |
|---|---|---|
| Above | Above | Expansion with entry |
| Above | Below | Employment with exit |
| Below | Above | Search without jobs |
| Below | Below | Contraction with exit: unemployment that the rate hides |

The usual state and the scales use only earlier quarters, so a phase can be named at the origin. The forecast state $\hat s_{c,t+1}$, with the usual state of its own quarter, has a phase too.

**Return and turn.** The pooled step of the plane and its split are those of SO1,

$$
\mathbf x_{c,t+1}-\mathbf x_{c,t}=\mathbf A\,\mathbf x_{c,t}+\boldsymbol\eta_{c,t},\qquad \mathbf A=\mathbf J-\mathbf R,\quad \mathbf J=\tfrac12(\mathbf A-\mathbf A^{\top}),\quad \mathbf R=-\tfrac12(\mathbf A+\mathbf A^{\top}).
\tag{23}
$$

$\mathbf J$ turns the state and keeps its energy; $\mathbf R$ takes energy away. The decay is $-\operatorname{tr}(\mathbf A)/2$ and the turn $(A_{21}-A_{12})/2$: its sign says which rate leads the other. The same fit on the forecast steps, $\hat{\mathbf x}_{c,t+1}-\mathbf x_{c,t}$, gives $\hat{\mathbf A}$, and the comparison says whether the forecaster returns to the usual state as fast as the cities do.

**A condition that is not enough.** SO1 gives a Hamiltonian reading to a plane when $\mathbf R$ is positive semidefinite. On short series that condition is met by anything. In simulations of 23 cities whose rates never return, with survey error and scaled as in SO1, $\mathbf R$ was positive semidefinite in every sample, with 24 quarters and with 71 (`docs/probes/so3_phase_power.py`). On the data of 2007 to 2012 the decay was 0.10, inside the interval of a walk without return (0.08 to 0.15), and no turn was seen (`docs/probes/so3_phase_planes.py`). The reading therefore needs two conditions: $\mathbf R$ positive semidefinite, and a decay above the 95th percentile of the walk without return. With the whole line the second one works: a return of 5% by quarter, a half-life of about three years, passes it in 89% of the samples, if cities do not share their noise. With the 24 quarters before the shocks it passes in 17%.

**Energy of each input.** Let $\Delta\hat{\mathbf x}=\hat{\mathbf x}_{c,t+1}-\mathbf x_{c,t}$ be the forecast step and $\boldsymbol\varphi_j$ the exact Shapley part of input $j$ in it, a vector with one entry for each rate, computed on the combinations of (Ec. 7) with the usual states held fixed. With $\boldsymbol\varphi_0$ the mean step over the past origins, so that $\Delta\hat{\mathbf x}=\boldsymbol\varphi_0+\sum_j\boldsymbol\varphi_j$,

$$
\hat H_{c,t+1}-H_{c,t}=\bar{\mathbf x}^{\top}\Delta\hat{\mathbf x}=\bar{\mathbf x}^{\top}\boldsymbol\varphi_0+\sum_{j=1}^{J}W_j,\qquad W_j=\bar{\mathbf x}^{\top}\boldsymbol\varphi_j,\quad \bar{\mathbf x}=\tfrac12\bigl(\mathbf x_{c,t}+\hat{\mathbf x}_{c,t+1}\bigr).
\tag{24}
$$

The sum is exact because the energy is quadratic. $W_j>0$ says that input $j$ takes the forecast away from the usual state of the city; $W_j<0$, that it brings it back. Two inputs that raise unemployment by the same amount can have opposite $W_j$: one deepens a contraction and the other undoes an expansion. The sign of $W_j$ is confirmed by the rule of (Ec. 10). This joins the phase reading of SO1, which was fitted outside its forecaster, to the reasons of SO2. No search has been made for earlier uses, so no novelty is claimed.

### Contrast against reports

Three readers fill in one form for each city report, without seeing the forecast, and a program checks every quote letter by letter, as in SO2. With $s_{cj}$ the direction voted for input $j$ in the report of city $c$, $d_{cj}$ the direction in the data, and $P_{cj}$ the other cities whose reports of the same year state a movement of $j$, the advantage of the own report is

$$
\Delta_{cj}=\mathbf 1[s_{cj}=d_{cj}]-\frac{1}{|P_{cj}|}\sum_{k\in P_{cj}}\mathbf 1[s_{kj}=d_{cj}],
\tag{13}
$$

and H3 states that its mean is positive. The reports quote the survey of their own city, so agreement is expected; what H3 measures is whether the reading finds it. H3 is tested only if the usable reports reach a minimum number of cities and years, fixed after they are counted and before they are read. A last-year reason is confirmed and documented, confirmed only, documented only, or open. When a report states the movement of employment and of participation, the phase that it describes is set beside the phase of the data, as a count. H3 counts only inputs that differ between cities. A national series is the same in the own report and in those of the others, so its advantage is zero by construction; its passages are described.

**Describing or explaining.** A report can repeat a figure or say why it moved. For each documented passage the readers also answer whether it names a cause (demand or activity, prices or energy, migration or labor supply, policy, other) and copy the words. In the second study a little under half of the passages named one, far more often for GDP and prices than for labor series. The count is described. A named cause is the reading of an institution. It can be proposed as evidence for an edge of the graph only while the graph is open, that is, before the outcomes are examined, and a person accepts it or not; one found later is shown beside the effect and changes nothing.

### Effects by margin

The causal graph states what is assumed. For shock $k$ at date $t_k$, let $E^{k}_c$ be the exposure measured before it and $D^{k}_c$ the dose received: the coverage of the contributions in 2012 for the payroll cut, where the exposure is the coverage in 2010, and the share of residents born in Venezuela in 2019 for migration, where the exposure is the share in 2013. The interviews of 2010 are not those of 2012, so the exposure does not share the survey error of the state before the shock. From the last period before the shock, $t_k-1$, to $t_k+h$, the margins of the observed change follow

$$
M^{q}\bigl(s_{c,t_k-1},s_{c,t_k+h}\bigr)=\alpha^{q}_{h}+\beta^{q,k}_{h}D^{k}_{c}+\boldsymbol\gamma^{q\top}_{h}\mathbf x_{c}+\varepsilon^{q}_{c,h},\qquad q\in\{e,p,u\},\qquad M^{u}=M^{e}+M^{p},
\tag{14}
$$

where $\mathbf x_c$ holds the controls that the graph requires and $E^{k}_c$ is the instrument of $D^{k}_c$. **Controls, fixed now.** For the payroll cut: exposure to migration, share of manufacturing in employment, mean of 2008 to 2010, and mean unemployment rate of 2008 to 2011. Until r08 manufacturing was the mean of 2010 and 2011, and 2011 comes after the exposure. For migration: exposure to the payroll cut, share of mining in the production of the department in 2013, and the same mean rate. Earlier formality is not a control. It is the dose of the payroll cut under another name (correlation of 0.92 between coverage and the share of private employees), and with it as a control only 16% of the dose would be left and the standard error would be about 2.6 times larger (`docs/probes/so3_h4_exposure_controls.py`). The price is a limit: the effect of the cut cannot be told apart from anything else that happened to formal cities in those years, and the trends before 2013 are the only check. The coverage of 2010 follows that of 2012 closely (0.99 after removing the other exposure), so the instrument costs almost no precision. The 2013 share rests on few respondents in 10 cities. Its sampling error weakens in about equal proportion its relation with the outcome and with the dose, so their ratio does not shrink toward zero, as a direct regression on the 2013 share would. With $\tilde E^{k}_c$ the exposure left after removing $\mathbf x_c$, the estimate is linear in the outcome, and

$$
\hat\beta^{q,k}_{h}=\frac{\sum_c\tilde E^{k}_c\,M^{q}_{c}}{\sum_c\tilde E^{k}_c\,D^{k}_c},\qquad \hat\beta^{u,k}_{h}=\hat\beta^{e,k}_{h}+\hat\beta^{p,k}_{h}.
\tag{15}
$$

Four limits go with these equations. The coefficient has a causal reading only if, without the shock, exposure would be unrelated to later changes given $\mathbf x_c$; past labor rates probably affect later ones, and then this condition is in doubt (10.1002/sim.70459), so trends before the shock are examined and reported. Since every city receives some dose, comparing doses also needs that cities would have responded alike to the same dose (10.1257/aer.20240137). The city rate includes migrants, whose unemployment may rise while that of nonmigrants does not (10.1177/01979183231162626), so both groups are also reported apart where the survey allows it. And a margin is an account, not a channel: a worker who loses a job and stops searching moves both.

To test a value $\beta_0$, let $r^{q}_c(\beta_0)$ be $M^{q}_c-\beta_0D^{k}_c$ after removing $\mathbf x_c$, which includes a constant. The statistic and its probability with $B$ reassignments $\tilde E^{(b)}$ of the exposure left over the cities are

$$
S(\mathbf v,\beta_0)=\frac{\bigl|\sum_c v_c\,r^{q}_c(\beta_0)\bigr|}{\sqrt{\sum_c v_c^{2}\,r^{q}_c(\beta_0)^{2}}},\qquad \pi^{q,k}_{h}(\beta_0)=\frac{1+\sum_{b=1}^{B}\mathbf 1\bigl[S(\tilde E^{(b)},\beta_0)\geq S(\tilde E^{k},\beta_0)\bigr]}{1+B},\qquad q\in\{e,p,u\},
\tag{16}
$$

and the 95% interval holds the values with $\pi>0.05$. The denominator protects the test when cities differ in noise: without it, if Cucuta were twice as noisy as the others, a true value would be rejected in 26% of the samples. With it, the interval for migration with Cucuta has no useful limits, because one city cannot show its own noise. That result is therefore shown with the numerator alone as statistic, and with the warning that it assumes equal noise. The effect reported is the interval times the distance between the quartiles of the dose (3.3 points of migrant share, 10 points of coverage), for $q=u$ first and then for its two margins.

**Dates.** For the payroll cut, in force in May 2013 and January 2014, the period before is 2012 and the changes run to 2015. For migration, the period before is 2014, the last year before the border closed in August 2015, and the changes run to 2019. The paths after those years, up to 2026, are descriptive.

**A second estimate, from the forecaster.** A forecaster that saw nothing after the last quarter before the shock, $T_k$, says what each city would have done if the past relations had gone on. The gap between that forecast and what happened is read in the same margins and set against the dose:

$$
\Delta^{q,k}_{c,h}=M^{q}\bigl(\hat s_{c,T_k+h\mid T_k},\,s_{c,T_k+h}\bigr)=a^{q}_{h}+b^{q,k}_{h}D^{k}_{c}+\boldsymbol\lambda^{q\top}_{h}\mathbf x_{c}+\nu^{q}_{c,h},\qquad \Delta^{u,k}_{c,h}=\Delta^{e,k}_{c,h}+\Delta^{p,k}_{c,h},\qquad h=1,\dots,4,
\tag{25}
$$

with $E^{k}_c$ as instrument and the test of (Ec. 16). It follows the use of forecasts as the missing comparison when no city is left untreated (arXiv:2312.05858), applied before to local labor markets in Italy (MPRA 104404). The constant $a^{q}_h$ holds what is common to all the cities, forecast error included, so it is never called an effect. Only $b^{q,k}_h$ is compared with $\beta^{q,k}_h$ of the same year. The forecaster reaches four quarters, so this estimate covers the first year of the payroll cut and says nothing of the third. For migration it covers the year after the border closed, when most of the dose had not arrived, and it is only described. The forecaster and the inputs are those of E1, and no input after $T_k$ is read.

A reason and an effect are compared by margin and never merged. A reason is causally supported only if its input is one that the shock moves, the signs agree in the same margin, and the interval of the effect excludes zero. With two shocks this comparison is descriptive. It is made only if an input of the forecaster is one that the shock moves; if none is, the paper says that the comparison is empty.

**Production, prices and informality in the effects.** After a shock they are part of its path: migration can move the prices and the production of a city, and the payroll cut was meant to move informality. Holding them fixed would remove part of the effect, so none is a control after the shock. Only values before it can be.

### Regions and variability

The effect of a shock cannot be read inside a region: with only the seven cities of the Caribbean or of the Central region, the test of (Ec. 16) needs a bound of 9 points or more. What can be read by region is the process itself. For a change $x_{c,t}$ of city $c$, in the region $g(c)$, minus its mean over time, let $a_t$ be the mean over cities, $\rho_{g,t}$ the mean of $x_{c,t}-a_t$ over the cities of region $g$, and $\omega_{c,t}$ the rest. The three parts are orthogonal, so

$$
\sum_{c,t}x_{c,t}^{2}=\sum_{c,t}a_t^{2}+\sum_{c,t}\rho_{g(c),t}^{2}+\sum_{c,t}\omega_{c,t}^{2},
\tag{17}
$$

and each share says how much of the movement is common to the country, shared by a region, or specific to a city. The region share is compared with the one of groups formed at random, because any grouping of few cities explains something by chance.

Before the shocks, with the four regions of the DANE survey that hold these cities, and Bogota apart (`docs/probes/so3_regions.py`):

| Region | Cities | Unemployment 2012 | SD of yearly change | Employment margin larger | Margins offset | Seasonal range |
|---|---|---|---|---|---|---|
| Caribbean | 7 | 10.7 | 1.96 | 53% | 86% | 2.2 |
| Eastern, with Cucuta | 4 | 12.7 | 1.80 | 55% | 80% | 3.0 |
| Central | 7 | 13.7 | 2.37 | 54% | 76% | 2.7 |
| Pacific | 4 | 15.6 | 2.28 | 55% | 84% | 3.0 |
| Bogota | 1 | 9.8 | 1.21 | 55% | 90% | 2.6 |

- **Regions differ in level; no difference in dynamics was found.** The level differs more than between random groups (probability 0.006). Volatility, dominant margin, offset and season do not (0.36 to 0.99). With 23 cities, small differences would go unseen.
- **Only the common part exceeds chance.** The country explains 11% of the yearly movement, the region 14% and the city 75%. Independent noise alone would give 4%, 17% and 78%, so the large share of the city can be survey error. This reference is shown in every period.
- **Region may matter in slower changes.** Of what is not common, its share grows from 17% in one year to 23% in two and 28% in three, still compatible with chance (0.12).
- **Differences between cities do not last.** The volatility of a city in the first half of the period hardly predicts the second (correlation 0.17), and its dominant margin does not (-0.15).
- **The offset between margins is not evidence by itself.** The margins have opposite signs in 82% of the yearly changes, and in 76% or more in every region. Survey error alone gives 82% to 83% in a simulation with no real change, because an error in the employed moves employment and participation together. The offset is therefore always reported beside this reference.

With the design frozen, three readings are reported without a hypothesis: the shares of (Ec. 17) in each period of the time line; the scores of H1, H2 and H5 by region and by city; and each effect without Cucuta and without each region in turn. A result that changes when a region leaves is described as local to it, not as an effect of that region.

### Groups of people

Let $\ell$ be a group of people, $\nu_{\ell}$ its share of the population of working age in the city, and $e_{\ell}$ and $p_{\ell}$ its employment and participation rates. City and quarter are omitted. Then

$$
e=\sum_\ell \nu_\ell e_\ell ,\qquad p=\sum_\ell \nu_\ell p_\ell ,\qquad \sum_\ell \nu_\ell =1.
\tag{18}
$$

Unemployment is not a mean of the rates of the groups with these weights, so it is always computed from $e$ and $p$. Between a state $a$ and a state $b$, each margin divides exactly by group into behavior and composition. With $\kappa^{e}=-50\,(1/p_a+1/p_b)$ and $\kappa^{p}=50\,(e_a+e_b)/(p_a\,p_b)$, and $q\in\{e,p\}$,

$$
M^{q}(a,b)=\kappa^{q}\sum_\ell \Bigl[\underbrace{\tfrac{\nu_{\ell,a}+\nu_{\ell,b}}2\,(q_{\ell,b}-q_{\ell,a})}_{\text{behavior}}+\underbrace{\bigl(\tfrac{q_{\ell,a}+q_{\ell,b}}2-\tfrac{q_a+q_b}2\bigr)(\nu_{\ell,b}-\nu_{\ell,a})}_{\text{composition}}\Bigr].
\tag{19}
$$

The mean rate is subtracted in the second term because the shares add up to one, so the sum does not change and a group with the mean rate has no composition part. The division of a mean into behavior and composition is known; here it is used inside the two margins. No search has been made for earlier uses of that kind, so no novelty is claimed. It applies to observed changes only, because the groups are not forecast. It is an account of who moved, not a cause. The parts are shown by sex, by age and by education, with intervals that include the survey error, and a part whose interval crosses zero is not named.

### Two economic readings

Both are described, without a hypothesis and without new training.

**Usual and recent.** Let $\bar u_{c,t}$ be the mean unemployment rate of city $c$ in the same quarter of the earlier years, five at least and without 2020 and 2021. The rate splits into it and the distance $u_{c,t}-\bar u_{c,t}$. For $q\in\{e,p\}$,

$$
M^{q}(s_{c,t},s_{c,t+h})=\theta^{q}_{0}+\theta^{q}_{1}\,\bar u_{c,t}+\theta^{q}_{2}\,(u_{c,t}-\bar u_{c,t})+\eta^{q}_{c,t},\qquad \theta^{u}_{i}=\theta^{e}_{i}+\theta^{p}_{i},
\tag{20}
$$

and the same regression is fitted to the margins of the forecast. In the data, $\theta^{q}_{2}<0$ says that a recent rise is undone, and through which margin. The forecaster tells the two apart if its own $\theta^{u}_{2}$ is negative and the interval of $\theta^{u}_{2}-\theta^{u}_{1}$, with cities and years drawn again, excludes zero. In the national study it did not. The mean of the past stands for the usual rate; it is not an estimate of the equilibrium rate, and an error in $u_{c,t}$ pushes $\theta_{2}$ below zero by itself, so the size expected from survey error is given beside it.

**A slowdown.** Let $\mathbf z^{(\kappa)}$ be the inputs of a case with the yearly growth of national activity and of the production of the department lowered by $\kappa$ points over the last four quarters, and everything else as it was. The response of the forecast by margin is

$$
G^{q}_{c,t}(\kappa)=F^{q}\bigl(\mathbf z^{(\kappa)}_{c,t}\bigr)-F^{q}\bigl(\mathbf z_{c,t}\bigr),\qquad G^{e}+G^{p}=\hat u_{c,t+h}\bigl(\mathbf z^{(\kappa)}\bigr)-\hat u_{c,t+h}(\mathbf z).
\tag{21}
$$

It is read for $\kappa$ of 0.5, 1, 1.5 and 2 points, and for growth 2 points higher, at one to four quarters, with the growth expected by the IMF kept and also lowered alike. Beside it goes the slope of later changes of unemployment on past growth in the 23 cities, given the rate and its last rise. National growth is one series, so that slope rests on few independent years and its interval will be wide. The sign of the response is imposed by (Ec. 29), so only its size, its margin and its horizon are results, and the response of the version without the sign is shown beside it. The size is also set against the relation published for Colombia (10.32468/be.1039), which is one of sixteen quarters and of the whole country. The exercise changes what the forecaster reads. It is not a scenario of the economy.

### A shock that repeats: the yearly rise of the minimum wage

The payroll cut is one date in 23 cities, and no input of the forecaster carries it. The minimum wage is different on both counts: the decree raises it every January for the whole country, it binds more where local wages are low, and its level against local wages is an input of the forecaster. Let $B_{c,y-1}$ be the bite, the legal wage of year $y-1$ over the 70th percentile of the wages of city $c$ in that year, known before the rise, and let $g_y$ be the rise of the decree of $y$, in percent. Their product is the number of points by which the decree alone raises the minimum wage against the wages of the city. With $\bar s_{c,y}$ the mean of the rates of the year,

$$
M^{q}\bigl(\bar s_{c,y-1},\bar s_{c,y}\bigr)=a^{q}_{c}+b^{q}_{y}+\theta^{q}B_{c,y-1}\,g_{y}+\eta^{q}_{c,y},\qquad q\in\{e,p,u\},\qquad \theta^{u}=\theta^{e}+\theta^{p}.
\tag{27}
$$

The effects of year $b^{q}_y$ take out all that is common to the country, the growth and the inflation of that year included, and the effects of city $a^{q}_c$ take out its trend. What identifies $\theta^{q}$ is whether the cities with a higher bite move more in the years of a higher rise. The years are 2009 to 2019 and 2022 to 2025, fifteen changes; 2020 and 2021 stay out, and 2026, with three quarters, is described apart. The result is $\theta^{q}$ times the mean distance between the quartiles of the bite times the mean rise.

The rise is national, so there are fifteen events and not 345, and the draws deal whole years or whole cities. With $\tilde D$ the dose $B_{c,y-1}g_y$ after removing both sets of effects and $r^{q}(\theta_0)$ the residual of $M^{q}-\theta_0 D$, the statistic is

$$
S(\mathbf v,\theta_0)=\Bigl|\sum_{c,y}v_{c,y}\,r^{q}_{c,y}(\theta_0)\Bigr|.
\tag{28}
$$

It is compared with two sets of draws: the rises dealt again among the years, and the rows of the bite dealt again among the cities. Each set gives an interval, the values not rejected at 5%, and the wider one is reported. The probability of zero is the larger of the two. Version r10 divided the sum by the spread of its parts by year or by city. That division was removed before the effect was read, because the bite of a city changes little: after dealing the years, 92% of the draws gave a value as large as that of an effect without limit, so no size could be rejected (`docs/probes/so3_wage_test_check.py`). Without the division, years or cities of unequal noise are a limit that the coverage on shuffled data measures.

**What it needs to be read as an effect.** Without the decree, the cities with a high bite would not have moved differently in the years of a high rise. The rise of the following year, which the city does not know yet, checks it: it may not be related to the change of this year. The bite is high in poor cities. If they also react more to the national cycle, and rises follow the cycle, the estimate mixes both, so the sensitivity of each city to the cycle enters as a check. With a dose that every city receives, the comparison also needs that cities would have responded alike to the same dose (10.1257/aer.20240137). It says nothing about formality or wages.

**Reason and effect of the same input.** This is the first shock that moves an input of the forecaster, so the comparison of the paragraph above is not empty by construction. The part of the minimum wage is separated from informality inside its block with the nested rule of the second study. A reason counts as causally supported only if its sign is that of the effect in the same margin and the interval of the effect leaves zero out.

## Causal graph

Frozen before outcomes are examined. It does four things: it states each assumed edge with its evidence; it gives, by a program that lists the open paths, the controls $\mathbf x_c$ of (Ec. 14); it implies relations that the data of 2007 to 2012 can contradict; and it shows which effects change when a doubtful edge is removed or reversed. It does not turn a reason into a cause.

Unemployment is computed from employment and participation, so no arrow claims to explain it apart from them. Evidence on an edge has a type: quantitative (published estimate with its interval), qualitative (dated quote of a study), documentary (law, decree or report). No edge comes from the forecast, a biplot or a graph extracted by a language model without human review.

**How the arrows were reviewed.** Three language models of different providers judged 20 statements, each twice and in two orders, with two false ones mixed in. The three rejected both false ones. Their agreement is a reading of the text given to them, not evidence of an effect (`docs/SO3-CAUSAL-GRAPH-REVIEW.md`). The operator accepted the corrected arrows on 29 December 2026.

**First part: from the shocks to the margins.** A shock is written as what the city was before it, times the later event, because an event of 2015 cannot cause a share measured in 2013.

| Edge | Role | Evidence | State |
|---|---|---|---|
| Coverage of contributions in 2010 x payroll cut of 2013 to formal jobs per person of working age | Part of the effect sought | 10.1353/eco.2017.a676998; 10.1353/eco.2017.a676995; Law 1607 of 2012 | Supported |
| Same dose to informal jobs per person of working age | Part of the effect sought | The same two studies and law | Supported |
| Migration to participation | Effect sought | 10.1177/01979183231162626; Borrador 1119 of Banco de la Republica | Supported |
| Migration to employment, with no sign fixed | Effect sought | 10.1186/s12651-022-00318-3; 10.2478/izajodm-2022-0005; 10.1177/01979183231162626 | Assumed |
| Ties with Venezuela before 2013 (trade, distance) to the migrant share of 2013 | Confounder in Cucuta, Riohacha and other border cities | To be documented | Assumed |
| Ties with Venezuela before 2013 x crisis to employment | Same confounder | To be documented | Assumed |
| Mining share before the shock x fall of oil prices to employment | Confounder in the migration window and at the end of the payroll window | Departmental accounts of DANE; estimates to be attached | Assumed |
| Manufacturing share up to 2010 to coverage of contributions and to later employment | Confounder | GEIH 2008 to 2010 | Assumed |
| Migration to the prices of what is not traded, and to production of the department | Part of the effect; never a control after 2014 | To be documented | Assumed |
| Minimum wage against local wages, before the shock, to informality and to employment | Common decree, unequal bite | Borrador 1023 of Banco de la Republica | Assumed |
| Sensitivity of the city to the cycle before 2013 x national activity to employment | Common cycle with unequal bite | To be documented | Assumed |

**What is not an arrow.** Employment is the sum of formal and informal jobs, so neither of them causes it: the effect on employment is the sum of the first two rows. Earlier formality is the dose under another name, a limit. The meeting of both shocks in the same cities is a correlation (-0.19), a check. Movements between cities break the comparison, and are checked by leaving neighbors out.

**What the graph leaves open.** The trend of a city before the shock; the size of its firms; the profit tax of Law 1607 and Law 1429 of 2010, which came with the cut; schooling and age; and the pandemic in the paths after 2019. With 23 cities they cannot all be controls. Each enters alone, as a sensitivity, and the placebo dates test the earlier trend.

**Second part: from the inputs to the margins.** The payroll cut and migration are not inputs of the forecaster, so its reasons cannot speak of them. The reasons speak of the inputs, and need arrows of their own. The sign is that of the effect on the rate of employment or of participation, fixed before any reason is compared. An arrow without a sign is never counted.

| Input | To employment | To participation | Why |
|---|---|---|---|
| Permits | Positive | None | Work in building after approval |
| National activity; production of the department; expected growth | Positive | No sign: more openings attract, and a better income at home lets others leave the search | Demand for labor |
| Policy rate | Negative | None | Dearer credit, lower demand |
| Minimum wage against local wages | Negative | No sign | Cost of formal work |
| Graduates | None at one quarter | Positive | They enter the search for work |
| Enrolment at SENA | None at one quarter | No sign: students leave the search now and return later | Both directions |
| Taxes; inflation of the city; informality | None | None | Signals of activity, or part of the same survey, not causes |

These signs come from economic argument. Each one still needs a study or a dated quote, and stays assumed until it has one. The operator closes this part before the reasons of any quarter after 2012 are calculated.

**The same graph in layers.** The accepted arrows are also drawn by level and by period, without adding, removing or turning any of them: the country (activity, policy rate, prices, decree), the department (production), the city (bite, informality, permits, graduates) and the two margins, for 2007 to 2012, 2013 to 2019, 2020 to 2021 and 2022 to 2026. The arrow of the minimum wage against local wages is the one that (Ec. 27) estimates; the operator closed it on 29 December 2026 with a negative sign for employment and none for participation. A report of a city marks an arrow that it documents and never adds one.

## Contrast of the reasons with the graph

The graph is not built with the reasons. In a synthetic panel where no input moves anything, Shapley values and integrated gradients still agree on the leading reason in 74% of the cases for employment and 68% for participation, because both explain the same forecaster, noise included (`docs/probes/so3_reasons_as_edges.py`). Reasons that proposed arrows would find causes where there are none. The order is therefore one: the graph is closed, the reasons and the reports are read apart, and then they are compared.

Let $\mathcal A$ be the arrows with a sign $\sigma_{jq}\in\{-1,1\}$, written for the margin, so that the sign of employment is reversed because more employment lowers unemployment. For the cases $\mathcal N$ with a reason of series $j$ confirmed in margin $q$, $\phi^{q}_{j}(c,t)$ its part and $\delta_{j}(c,t)$ the change of the series from the past origins to the case,

$$
A=\frac{1}{|\mathcal A|}\sum_{(j,q)\in\mathcal A}\frac{1}{|\mathcal N_{jq}|}\sum_{(c,t)\in\mathcal N_{jq}}\mathbf 1\bigl[\operatorname{sign}\phi^{q}_{j}(c,t)\,\operatorname{sign}\delta_{j}(c,t)=\sigma_{jq}\bigr],\qquad \pi_A=\frac{1+\sum_{b=1}^{B}\mathbf 1[A^{(b)}\geq A]}{1+B},
\tag{26}
$$

where $A^{(b)}$ is the same count with the signs dealt again among the arrows. Every arrow weighs the same, so a series with many cases does not decide. The parts of a block are divided among its series with the nested rule of the second study, because a block joins series of opposite sign. A reason enters only if it is larger than the 95th percentile of the parts that the same forecaster gives in the panel without signal.

**Card by arrow.** Sign expected; sign and size of the reason; cause that a report of the city named; effect estimated, where a shock moves that input. Each column is filled without seeing the others. The card says *agrees*, *disagrees* or *no reading*.

**What a disagreement is for.** A strong reason without an arrow may come from a common cause or from a missing arrow. It is listed for later studies and never changes this graph.

**What it cannot show.** Agreement says that the forecaster learned relations of the expected sign. It does not make them causal, and few arrows with a sign leave $\pi_A$ with few possible values. It is described, without a hypothesis.

## Evidence of several kinds for an effect

A cause is not read from one number. For each shock and margin, evidence of different kinds is collected apart, each kind with its own error, and joined only at the end by a written rule. The idea is that of triangulation: agreement says more when the sources would fail for different reasons (10.1093/ije/dyw314).

| Kind | What it gives | How it is obtained | Why it could be wrong |
|---|---|---|---|
| Series of the 23 cities | Effect by margin with its interval | (Ec. 14) to (Ec. 16) | Another change in the same cities |
| Persons of the survey | Who moved: migrants or not, formal or not, by group | (Ec. 19), before and after the shock | Small samples by city |
| Laws and administrative records | Date, who is covered, size of the dose | Text of the law; contributions; migration records | Says that the shock existed, not what it did |
| Reports of the city | Cause that an institution named, with its words | Second question of the form | Reports quote the same survey |
| Published studies | Sign and size elsewhere or with other data | Estimate with its interval, copied by a person | Other period, other population |
| Reasons of the forecast | Input that the forecast uses in that margin | (Ec. 7) to (Ec. 10) | Association: it never counts as evidence of an effect and is shown beside it |

**Order of calculation.** (1) A person closes the graph with laws, published studies and reports up to 2012. (2) A program returns the controls. (3) The implications of the graph are tested on 2007 to 2012. (4) The whole procedure is run on the synthetic panel with effects of known size. (5) Placebo dates are run on 2007 to 2012. (6) Only then are outcomes after 2012 opened and the effects estimated, with (Ec. 14) and with (Ec. 25). (7) The other kinds of evidence are set beside each effect. (8) The reasons are contrasted with the graph.

**Validation of each effect.**

| Check | Question | Consequence of failing |
|---|---|---|
| Known effect | Does the interval hold a planted effect of 0, 2 or 4 points in about 95% of synthetic samples? | The estimator is not used |
| Implications of the graph | Do the data before the shock contradict it? | The edge is reviewed before outcomes are opened |
| Placebo date | Does a false date before the shock give an effect? | No causal reading |
| Placebo outcome | Does an outcome that the shock cannot move, move? (10.1097/ede.0b013e3181d61eeb) | No causal reading |
| Omitted cause | How strongly would it have to be related to exposure and outcome to remove the effect, in units of the controls already used? (10.1111/rssb.12348) | Reported as a number |
| Another estimator | Does synthetic difference in differences, with the most and least exposed thirds, give the same sign? (10.1257/aer.20190159) | Reported as dependent on the estimator |
| Forecast without the shock | In the first year, does (Ec. 25) give the same sign as (Ec. 14)? | Reported as dependent on the estimator |
| One region or city out | Does the sign hold? | Described as local |

(Ec. 14) is already a local projection in differences, one regression for each year after the shock (10.1002/jae.70000), so that estimator of the thesis is the main one here. Every city receives some dose, so there are no clean untreated cities, and the synthetic comparison needs a cut in thirds that loses information; it is a check. For the payroll cut a candidate placebo outcome is employment in the public sector, which the law did not cover; a person confirms it with the text of the law. For migration none has been found.

**Grades, fixed before the effects are known.**

| Grade | Needs |
|---|---|
| Supported by several kinds | The interval leaves zero out, both placebos pass where they exist, the sign holds without each region, and a law or record of the mechanism and a published estimate of the same sign exist |
| Estimate only | The interval leaves zero out and the placebos pass, without the rest |
| Documented only | Laws, reports or studies state the effect, and the interval holds zero |
| Open | Any other case |

If kinds of evidence have opposite signs, both are shown and the grade is open. With 23 cities the likely grade is "documented only", because the design sees only effects of nearly four points. A language model may find passages; it never proposes a sign, a grade or an edge that a person has not read.

## Documents

Documents are the only kind of source that never enters a forecast. Reports check reasons; studies, laws and decrees support edges of the graph.

| Set | Covers | State | Use |
|---|---|---|---|
| ICER, DANE and Banco de la Republica | One report a year by department, with the labor market of its capital, up to 2015 | 2012, 2013 and 2015 opened for some departments; other years to be checked | H3 and the payroll window |
| Urban labor market reports, DNP | 13 metropolitan areas, by quarter; the series seems to start in 2021 | Cucuta, fourth quarter of 2025, opened | H3 in the recent period, in 13 cities only |
| Regional bulletins, Banco de la Republica | Regions, by quarter | The site blocks automatic download: manual | Possible bridge for 2016 to 2020, and second document of a city and year |
| Studies, laws and decrees | Edges of the graph | Listed in `SO3-DATA-AND-DOCUMENTS.md` | Causal graph |

These reports quote the DANE survey. A match shows that an institution recorded the movement; it does not verify the figure. They are published after the origin, so they check past movements and never enter the forecast.

**A second document.** In the second study a second report for each case raised the documented share of the last-year weight from 0.15 to 0.25. Where a regional bulletin exists for the same year, it is read with the same form and counted apart; the marks of the first report do not change. A person reads a random sample of the passages, with the city of the report in view: in the second study that name was missing from the sheet, and half of the passages could not be judged.

## Checks already made

`docs/probes/so3_margin_identity_check.py`, on synthetic numbers:

- The parts of (Ec. 7) add up to each margin of the forecast and to the Shapley parts of unemployment, with residuals below 1e-14.
- Those of (Ec. 9) add up along the path, within the error of the integration.
- The slopes of (Ec. 15) add up, and so do the parts of (Ec. 17) and (Ec. 19) (`docs/probes/so3_groups_identity_check.py`).
- The mean of the members' margins differs from the margin of the mean, as stated.

`docs/probes/so3_h2_reference_check.py`, `so3_h5_reasons_check.py` and `so3_h4_test_check.py`, on synthetic outcomes:

- H2: a forecaster that adds nothing to the mean of the city is never accepted. With the 47 quarters and three references it is accepted in 6% of the samples if the inputs explain 30% of the variance of the next movement, and in 26% if they explain 60%. The seasonal references are not in this simulation.
- H5 is accepted in 5% of the samples without signal; in 24%, 53%, 83% and 97% as the inputs move both margins more; and in 8% when they move only employment. These figures assume ten years of forecasts; the time line gives 47 quarters, and its table shows the figures by length. Comparing confirmed with unconfirmed reasons was discarded: the members agreed in at least 90% of the cases.
- The test of (Ec. 16) rejects a true value in 4% to 5% of the samples in the four designs of the table below, and in 3% to 5% if the city with most weight is twice as noisy. If cities of a region shared 30% of their noise, it would reject in 18% for migration without Cucuta. Region effects correct this, but then no useful bound is left for migration. The share of (Ec. 17) at the horizon of each effect is therefore reported beside it. If that share exceeds the one of random groups with a probability below 0.05, the effect of migration is given without a causal reading. The rule is weak: in simulations of the judge-reviewer it detects a correlation of 0.3 in about 38% of the samples. The effect of migration is therefore stated as conditional on cities of a region not sharing their noise.

Detectable effects for employment are larger than the published ones: the power for a migration effect on the employment rate of the published size is 6% to 8% (`SO3-POWER.md`).

`docs/probes/so3_h4_subsets.py`: smallest bound, in points between the quartiles of the dose, that a true zero effect would meet in 80% of the samples. Spread of the outcomes from 2007 to 2012. The only control is the other exposure, so these figures are the ones of version 03 and are kept for the comparison between regions; those with the fixed controls are given above.

| Cities | Payroll, 3 years, all 23 | Migration, 5 years, without Cucuta |
|---|---|---|
| Main reading | 2.5 | **2.7** |
| Also without the Caribbean | 2.6 | No limit |
| Also without the Eastern region | 2.4 | 2.8 |
| Also without the Central region | 4.4 | 4.2 |
| Also without the Pacific | 2.9 | 2.8 |
| Also without Bogota | 2.9 | 2.8 |
| Region effects | 2.5 | No limit |

With Cucuta, the test of (Ec. 16) gives no limit for migration, and its numerator alone 2.5. Without Cucuta, payroll gives 2.3. The payroll result depends most on the Central region. The migration result depends on the Caribbean: without its seven cities the test says nothing. It is therefore described as a comparison led by the Caribbean cities, not as a pattern of the whole country.

`docs/probes/so3_power_margins.py`, on data from 2007 to 2012: minimum detectable effects in points of unemployment.

| Shock | Unemployment rate | Employment margin | Participation margin |
|---|---|---|---|
| Migration, per point of Venezuelan-born share | 0.53 to 0.60 | 0.93 to 1.11 | 0.74 to 0.84 |
| Payroll, per 10 points of coverage | 1.7 to 2.0 | 3.2 to 3.8 | 2.5 to 2.9 |

The margins move against each other, in part through survey error, so each one varies more than the rate. This is why the rate is read first. The spread at five years comes from a single window before the shocks, so the figures for migration are uncertain.

`docs/probes/so3_h1_power.py`, `so3_h5_conditions.py` and `so3_h4_exposure_controls.py` (29 December 2026) give the figures quoted for H1, H5 and the controls of the effects. The first two use synthetic data and the third only exposures, never an outcome after 2012. With the controls that hold only the other exposure, the 2010 instrument leaves the standard error of the payroll effect at 1.03 times that of an exposure without controls, against 1.02 for the 2012 coverage, so the 2.5 points of the table hardly change. The manufacturing share, the mining share and the earlier rate were not in that file. Their cost was measured on 29 December 2026 with the survey files and the departmental accounts, and it is what withdraws H4.

`docs/probes/so3_survey_2007_2012.py` rebuilds the yearly unemployment rate of the 23 cities from the survey files with a largest difference of 0.16 points from the published rates. The dictionaries of 2007, 2012, 2019, 2021, 2024 and 2026 ask the pension question to all the employed, in the same words and with the same codes, so one definition of informality is possible. The survey files of 2021 and 2024 have not been opened to confirm it.

`docs/probes/so3_phase_planes.py` and `so3_phase_power.py` give the figures of the phase plane. The parts of (Ec. 24) add up to the change of energy with a residual below 1e-15, on synthetic numbers.

Novelty of (Ec. 7): three searches on 26 December 2026 found no work that divides forecast attributions by an accounting margin. The two-factor division of the observed change is known. The claim stays provisional.

## Decisions left to the design record and the protocol

1. Migration exposure: the 2013 migration module instead of the 2005 census (recommended; (Ec. 14) assumes it).
2. Main payroll outcome: the thesis asks for formality, with worker microdata. The effects are read on unemployment; formality is reported beside it if the definition of informality below covers 2010 to 2015.
3. One definition of informality for 2007 to 2026, and of the wage that divides the minimum wage. If the survey question changes in a way that breaks it, the local structure leaves the reference version and stays as a description.
4. The smallest change counted in H2, $\delta$, the seasonal treatment of the series, and the minimum number of reports for H3.
5. Extension of the macroeconomic inputs to 2026, with the dates on which each one was released.
6. For migration before 2019, the share of the same year as dose.
7. Settled: the bounds with the fixed controls exceed 2.9 points, so H4 becomes an estimate.
8. Harmonized levels of education across the change of question in 2022, and the characteristics of people in the files of every year.
9. Weight of 2020 and 2021 in training, and number of past origins.
10. Exact list of the base methods and of the inputs of the reference version.
11. Whether the changes that start before 2020 and end in it count as past origins.
12. The version that makes the stored forecasts of the present (recommended: the reference version).
13. Settled: local projections are (Ec. 14), and synthetic difference in differences enters as a check.
14. A placebo outcome for each shock, accepted by a person before outcomes after 2012 are opened.
15. Evidence for each arrow of the second part of the graph, accepted by a person.
