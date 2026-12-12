// Report, AIFo HS2026 mini-project, team 13.
// Build (from team13/):  uv run --no-project --with typst python report/build.py
// Figures come from src/report_timber.py and src/report_figures.py (made at 16 cm width, text >= 10 pt).

#set document(title: "Which spruces should be felled? Team 13")
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.2cm), numbering: "1")
#set text(size: 12pt, font: "New Computer Modern", lang: "en")
#set par(justify: true, leading: 0.55em, spacing: 0.75em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => { place.flush(); block(above: 1.1em, below: 0.6em, text(size: 14pt, it)) }
#show figure.caption: set text(size: 10pt)
#set figure(placement: auto, gap: 0.5em)
#set place(clearance: 1.1em)
#show table: set text(size: 10pt)
#show table: set par(justify: false)
#set table(stroke: none, inset: (x: 4pt, y: 2.4pt))
#show raw: set text(size: 10.5pt)

#let hl(body) = table.hline(stroke: 0.6pt)
#let disc(body) = block(
  fill: luma(244), inset: 7pt, radius: 3pt, width: 100%,
  [*Discussion.* #body],
)

#align(center)[
  #text(size: 17pt, weight: "bold")[Which spruces should be felled?] \
  #v(0.2em)
  AIFo HS2026 graded mini-project · Team 13 · [Name 1], [Name 2]
]

= Recommendation

*Fell 270 trees* (column `fell` in `felling_list.csv`). Only 270 trees pass the felling rule, so the crew limit of 351 is not reached. The list has an *expected net saving of CHF 17,882*: the felled trees would cause an expected loss of CHF 39,482 if they stayed standing, and felling them costs 270 × CHF 80 = CHF 21,600. *The trees left standing still carry an expected loss of CHF 39,830*, from about 195 infested trees that we cannot identify. Each of them has a probability below its break-even point, so felling it would cost more than it saves on average. Most fellings lie in two clusters in the south and along the northern edge of the district (@fig-map).

*Check these 60 trees for bore dust next* (`check_list.csv`, led by T469810, T262450 and T391553). They are mostly valuable trees (median value CHF 305 against CHF 97 for the district) whose probability is close to their break-even point, so a check result is likely to change the decision. Together the checks are worth an expected CHF 1,892. The largest uncertainty is the district share of 8.5% from the aerial survey. If it were twice as high, the crew limit would be reached and the expected saving would almost double (@tab-whatif).

= Exploratory data analysis

We started from the raw `train/` files: 3,780 district trees, 557 felled trees and 618 inspected trees. Several crews and surveys collected them, so we expected data problems. This section records what we found before any repair. The statistics of the cleaned files are in @tab-stats at the end of the cleaning section.

*Diameter and height.* Histograms of the raw district file (@fig-raw-hist) are dominated by a bulk of ordinary trees, but a few values sit far to the right: diameters up to 532 cm and heights up to 347 m. The next-largest diameters and heights after those extremes sit near 78 cm and 50 m. The height histogram also has a spike at 0 (155 trees in the district file alone), and 363 heights are empty. The same pattern appears in the felled file (one diameter of 446 cm, one height of 307 m, 32 zeros, 47 missing) and in the inspected file. Plotting raw diameter against raw height for all three files (@fig-raw-problems, left) makes the pattern clear: four small groups of points lie a factor of ten away from the main cloud. Trees recorded as 2–5 cm diameter with heights of 20–35 m are not possible as written. We read these as unit or decimal mistakes, not as real giant or dwarf trees.

#figure(image("/figures/report_eda_raw_histograms.png", width: 100%), placement: none,
  caption: [Raw `district_trees.csv`: histograms of diameter and height. The dashed line marks 100 cm / 60 m. The height panel also shows the spike at 0 and the missing count.]) <fig-raw-hist>

#figure(image("/figures/report_eda_raw_problems.png", width: 100%), placement: none,
  caption: [Raw `train/` files. Left: diameter against height (log axes, zeros left out). Red: values that are 10× too large or too small. Right: eleven spellings of the four aspects.]) <fig-raw-problems>

*Categories.* Aspect appears under eleven spellings of the same four directions: S, SÜD, Süd, south, "s ", W, West, Westen, "w ", N and E (@fig-raw-problems, right). Crew (A–D), survey batch (1–4) and the yes/no label for infestation already use one spelling each. Bore dust in the district file is "found", "not found", or empty (3,535 empty cells out of 3,780). Empty means the tree was not checked, so it is not a measurement error.

*Duplicates.* 113 district rows, 17 felled rows and 18 inspected rows repeat a `tree_id`. All of these are exact copies of another row.

*What else the data show.* Among the inspected trees, 304 are labelled infested and 314 healthy. On the map (@fig-mapcorr, left) the infested trees are not spread evenly: they cluster in the south and along the northern edge. Site properties overlap strongly (@fig-mapcorr, right): altitude with spruce share (0.70) and with water deficit (−0.65), and north with spruce share (0.63). Diameter and height move together (0.93). Compared with healthy trees, the infested ones sit lower, on drier sites and in somewhat larger trees, and fewer of them face west (@fig-box). Infested shares by crew (45–56%) and survey batch (47–52%) look similar, so there is no obvious collection bias by crew or batch.

#figure(image("/figures/report_eda_map_corr.png", width: 100%), placement: none,
  caption: [Left: inspected trees on the district map (grey: district trees; green: healthy; red: infested). Right: correlations between the numeric columns of the inspected trees (values shown where |r| ≥ 0.4).]) <fig-mapcorr>

#figure(image("/figures/report_eda_boxplots.png", width: 92%), placement: none,
  caption: [Tree and site properties of the inspected trees, healthy vs. infested ("inf."). Bottom right: share of infested trees per aspect. Drawn after cleaning so that the axes are not warped by the outliers of @fig-raw-hist.]) <fig-box>

= Data problems and cleaning

For each problem above we chose a repair that can run on any new file with the same columns. The order is: one spelling for every category; repair unit mistakes; mark remaining impossible values and placeholders as missing; remove duplicate rows; estimate the holes that are left.

*Categories.* Aspect is reduced to its first letter and mapped to north, east, south or west. Crew stays as A–D, survey batch as 1–4, and infestation as yes/no. A row with a value outside these lists is dropped; `train/` has no such rows. Empty bore dust stays empty: it means "not checked".

*Unit mistakes.* Diameter above 100 cm and height above 60 m are divided by 10. Diameter or height above 0 but below 10 is multiplied by 10. The cut-offs sit in the gap between the main cloud and the extremes in @fig-raw-problems, not at a multiple of the standard deviation, because the extremes inflate the standard deviation themselves. Water deficit, spruce share and altitude have no second cluster, so they are not rescaled.

*Impossible values and placeholders.* A height of 0 is treated as missing, not as a real height. Values outside physical ranges (for example spruce share outside 0–100, or coordinates far from the district) also become missing.

*Duplicates.* For the same `tree_id`, and for the same place (east, north, altitude, aspect), we keep the copy with the most real measurements.

*Missing diameter and height.* Diameter and height predict each other well (correlation 0.93 on the inspected trees). A missing height is estimated from a straight line fitted on diameter, using only the trusted rows of that file. A missing diameter is estimated from height the same way. If both are missing, the tree gets the mean diameter and height of its five nearest neighbours by east and north. Any other numeric hole that is still open gets the column median. Two columns are never estimated: biomass (it is the quantity we later predict) and bore dust (most district trees were simply not checked).

After these steps the three files have 3,667, 540 and 600 rows. @tab-stats summarises the cleaned numeric columns. Every cell that the later steps need holds a value, except bore dust, which stays empty for trees that were not checked.

#figure(
  placement: none,
  table(
    columns: (auto, auto, auto, auto, auto, auto, 1.2em, auto, auto, auto, auto, auto),
    align: (left,) + (right,) * 11,
    hl[],
    table.header([*Column*], [*mean*], [*SD*], [*min*], [*median*], [*max*], [], [*mean*], [*SD*], [*min*], [*median*], [*max*]),
    hl[],
    table.cell(colspan: 6)[_District trees (3,667)_], [], table.cell(colspan: 5)[_Felled trees (540)_],
    [altitude (m)], [1,069], [133], [851], [1,049], [1,385], [], [1,075], [134], [857], [1,058], [1,384],
    [spruce share (%)], [71.6], [19.2], [35], [75], [100], [], [72.8], [18.9], [35], [80], [100],
    [water deficit (mm)], [127.1], [26.6], [68], [127], [197], [], [127.2], [26.0], [75], [126], [194],
    [diameter (cm)], [32.4], [11.4], [12.3], [30.7], [78.5], [], [30.0], [8.4], [13.0], [29.8], [48.1],
    [height (m)], [27.6], [6.2], [12.4], [27.4], [50.6], [], [26.4], [5.2], [13.4], [26.6], [39.7],
    [biomass (kg)], [–], [–], [–], [–], [–], [], [564.4], [402.5], [44.1], [474.0], [2,216.9],
    table.hline(stroke: 0.3pt),
    table.cell(colspan: 6)[_Inspected trees (600)_], [], [], [], [], [], [],
    [altitude (m)], [1,037], [135], [856], [997], [1,382], [], [], [], [], [], [],
    [spruce share (%)], [72.1], [18.7], [35], [70], [100], [], [], [], [], [], [],
    [water deficit (mm)], [131.7], [26.2], [76], [133], [192], [], [], [], [], [], [],
    [diameter (cm)], [33.3], [11.7], [12.6], [31.8], [73.0], [], [], [], [], [], [],
    [height (m)], [28.1], [6.0], [14.5], [28.1], [45.7], [], [], [], [], [], [],
    hl[],
  ),
  caption: [Statistics of the cleaned `train/` files (0 missing values in these columns). East and north are omitted here; after cleaning they stay inside the district bounds.],
) <tab-stats>

#disc[The hardest choices were the factor-of-ten cut-offs and how to fill missing heights. Both rest on the gap in the raw plots and on the strong link between diameter and height, not on a measured error of the estimates. We are least sure about the imputed heights: the line is fitted on each file separately, and we did not hold out trees to check how good the fill-ins are.]

= Timber value

*Step 1: raw model vs. power law.* We fitted two linear regressions on the 540 felled trees: raw (biomass \~ diameter + height) and on logarithms, $log("biomass") = log a + b log d + c log h$, which is the power law. Log predictions are transformed back with exp, so every RMSE is in kg. The training RMSE is 149.5 kg (26% of the mean biomass of 564 kg) for the raw model and 109.6 kg (19%) for the log model. The raw residuals form a curve (@fig-res): the mean residual by diameter quarter is +71, −62, −82 and +72 kg. The raw model also predicts negative biomass for 34 trees. A straight line cannot follow growth that accelerates with size, so the raw model underfits. The log residuals are centred on zero. Their spread grows with size, which is expected because the model makes roughly constant percentage errors (SD 14–17% in every diameter quarter). The exponents, about 1.9 for diameter and 1.2 for height, are close to the 2 and 1 of a trunk volume $d^2 h$. Residuals show no bias by crew, survey batch or aspect (group means within 0.02 on the log scale).

#figure(image("/figures/report_timber_a_residuals.png", width: 100%),
  caption: [Residuals (real − predicted, kg) of the raw model (left) and the log model (right) against diameter, training trees.]) <fig-res>

*Step 2: site properties.* We added one site property at a time and compared the mean 5-fold CV RMSE (@fig-cv, left). No property clearly helps. Altitude and spruce share reach 109.7 kg against 110.6 kg without, a gain below 1 kg, while the fold-to-fold SD is about 9 kg. Aspect makes the model worse (111.9 kg). We keep `altitude_m` because it has the lowest mean, but this is a weak choice. The final model is $"biomass" = 0.0237 dot d^(1.957) dot h^(1.062) dot e^(-0.000217 dot "altitude")$.

*Step 3: unseen trees.* With 10 repeats of 5-fold CV on the same folds (@tab-bio, @fig-cv right), the log model's error is about a quarter of the baseline's. The baseline predicts the mean biomass for every tree. A random forest with the same inputs is about 11 kg worse. We chose the model on CV only. The held-out test trees, used once at the end, confirm the order and the sizes.

#figure(
  table(columns: (auto, auto, auto), align: (left, right, right),
    hl[], table.header([*Model*], [*CV RMSE (kg)*], [*Test RMSE (kg)*]), hl[],
    [Mean baseline], [401.9], [390.9],
    [Log model + altitude], [108.6], [109.0],
    [Random forest], [119.7], [121.6], hl[]),
  caption: [Biomass RMSE on unseen trees. CV: average of 10 runs of 5-fold CV on the 540 training trees. Test: 180 held-out felled trees.],
) <tab-bio>

#figure(image("/figures/report_timber_b_cv.png", width: 100%),
  caption: [Left: 5-fold CV RMSE of the log model with one site property added (dots: folds, bars: SD over folds, dashed: no property). Right: CV RMSE of the three models ("log" = log model + altitude).]) <fig-cv>

*Step 4: extrapolation and the random forest.* 383 district trees (10.4%) lie outside the range of the felled trees: 366 are thicker than 48.1 cm (up to 78.5 cm) and 106 are taller than 39.7 m. Inside the range, the log model and the forest agree. Beyond it they split (@fig-extra). The forest goes flat at about 1,700 kg, because it can only average trees it has seen. The log model keeps rising to more than 6,000 kg. The test trees also end at 48.1 cm, so no data can decide between them. We trust the log model there because the power law has a physical meaning, and a 78 cm tree weighing the same as a 48 cm tree is not plausible. This is a judgement, not a measurement.

#figure(image("/figures/report_timber_c_extrapolation.png", width: 100%),
  caption: [Predicted biomass of all 3,667 district trees against diameter, for both models. Black: felled trees with their measured biomass.]) <fig-extra>

*Result.* With V = biomass × CHF 0.19/kg, the district holds 2,706,794 kg worth *CHF 514,291* (mean CHF 140 per tree, median CHF 97.5, range CHF 7.7–1,171). The 383 extrapolated trees carry CHF 165,008 (32.1%). With the forest they would be worth only CHF 117,171, a difference of CHF 48,000 or 9% of the total. Inside the range, both models give the same total (CHF 349,000 vs. 354,000). There the typical error is 109 kg ≈ CHF 21 per tree, and independent errors would largely cancel in the total.

#disc[Choosing by cross-validation matters. Training RMSE can only fall when a column is added, while CV showed that no site property really helps. We are least sure about the 383 trees beyond the felled range. Their biomass rests on the assumption that the power law continues, they carry a third of the value, and the test data cannot check them.]

= Infestation probability

*Logistic regression.* The features are east, north, altitude, spruce share, water deficit, diameter and aspect. Numeric features are standardised and aspect is one-hot coded (reference: east). There is no penalty and no class weight. Scaling makes the odds ratios comparable (per 1 SD), and it also lets the optimiser converge: unscaled, it stopped at a log-loss of 0.60 instead of 0.48. We dropped `height_m`. It correlates 0.93 with diameter, dropping it did not change the CV score (log-loss 0.4890 vs. 0.4893), and with both features the odds ratio of height flipped below 1 with an unstable interval. @fig-orcal (left) shows the odds ratios with 95% bootstrap intervals (500 refits). The risk rises with *water deficit* (3.66 per SD), *spruce share* (2.97) and *diameter* (1.67). It falls with *altitude* (0.38) and on *south* (0.22) and *west* (0.15) slopes compared with east. For east, north and aspect north the data cannot tell. Because altitude, spruce share, water deficit and north are correlated at 0.6–0.7, the odds ratios show associations in 600 trees, not separate causes.

*kNN on the coordinates.* We tried k from 1 to 150, with uniform and distance weights, and chose k by the mean log-loss over 5 folds (averaged over 10 runs, @fig-kroc left). Small k gives probabilities of exactly 0 or 1, and one wrong p = 1 costs a huge log-loss. Large k smooths away the clusters. The best is *k = 66 with distance weights* (log-loss 0.483). It is also the smallest k that never gives p = 1, so part of its win comes from avoiding p = 1. *Neighbour feature:* the share of infested trees among the 66 nearest inspected trees, added to the logistic regression. It is computed out-of-fold for inspected trees (`cross_val_predict`, so a tree is never its own neighbour) and refitted inside every CV fold.

#figure(image("/figures/report_infestation_or_cal.png", width: 100%),
  caption: [Left: odds ratios per 1 SD of the logistic regression (95% bootstrap interval). Red: raises the risk, blue: lowers it, grey: unclear. Right: calibration of the chosen model (10 × 5-fold CV pooled). Bars: chance variation (95%), grey band: ±0.1.]) <fig-orcal>

#figure(
  table(columns: (auto,) * 8, column-gutter: 3pt,
    align: (left,) + (right,) * 7,
    hl[], table.header([*Model*], [*TN / FP*], [*FN / TP*], [*Prec.*], [*Recall*], [*AUC*], [*Log-loss*], [*Calib.*]), hl[],
    [Baseline (p = 0.492)], [305 / 0], [295 / 0], [–], [0.000], [0.500], [0.693], [–],
    [Logistic regression], [222.9 / 82.1], [47.0 / 248.0], [0.751], [*0.841*], [0.846], [0.496], [0.055],
    [kNN (k = 66)], [229.5 / 75.5], [65.7 / 229.3], [0.752], [0.777], [0.853], [0.483], [0.108],
    [LR + neighbour share], [237.7 / 67.3], [56.8 / 238.2], [*0.780*], [0.807], [*0.872*], [*0.454*], [0.065], hl[]),
  caption: [Cross-validated performance (10 runs of 5-fold CV, threshold 0.5; confusion counts averaged over the runs; baseline precision undefined because it never predicts "infested"). Calib.: largest distance of a calibration bin from the diagonal.],
) <tab-models>

*Evaluation and choice.* All three models are far better than the baseline (@tab-models, @fig-kroc right). Our rule was to keep only calibrated models (no bin with at least 50 trees more than 0.1 from the diagonal) and then take the lowest log-loss. The kNN fails the calibration check: its middle bin (p ≈ 0.49, 131 trees) is 0.108 too high. *We chose the logistic regression with the neighbour share.* It has the lowest log-loss and the highest AUC and precision, and it uses both site properties and neighbours, which fits how beetles spread. Its calibration (@fig-orcal right) lies slightly below the diagonal for p between 0.3 and 0.7 (by 0.04–0.07). There p is a little too high, so the felling list would be a little too long. All deviations are inside the chance variation. Fitted on all 600 trees, it gives a mean `p_model` of 0.315 for the district trees, which is not yet corrected (Task 4).

#figure(image("/figures/report_infestation_k_roc.png", width: 100%),
  caption: [Left: mean CV log-loss of kNN against k (10 × 5-fold CV), dotted: chosen k = 66. Right: ROC curves (one 5-fold CV run).]) <fig-kroc>

#disc[High AUC is not enough. The felling rule needs calibrated values of p, and calibration ruled out the kNN even though its AUC is good. We are least sure about k = 66 and the size of the neighbour gain. Both were chosen by CV on the same 600 trees used to evaluate them. The gain over the plain logistic regression (0.042 in log-loss) is about as large as the fold-to-fold SD (0.05).]

= Correcting the probabilities

*Step 1: sampling.* `p_model` has the sample share (295/600 = 0.492) built in as its prior. We replace it with the district share of 0.085 using the formula of the handout. This multiplies the odds of every tree by 0.096 (about 1/10.4), so the ranking stays the same. The mean `p_prior` is 0.091, close to the district share. This suggests the model is calibrated and the district resembles the inspected trees. The correction matters for the decision: with `p_model`, 1,248 trees would pass the felling rule, with `p_prior` 265.

*p = 0 or 1.* A tree with `p_model` exactly 0 or 1 keeps `p_prior` = 0 or 1, and no bore-dust result can move it (its odds are 0 or infinite). Our logistic regression cannot output these values: its p is strictly between 0 and 1 (district range 0.008–0.987). A kNN alone can, when all neighbours share one label, which is one more reason against it.

*Step 2: bore dust.* The posterior of Step 1 is the prior of Step 2. "Dust found" multiplies the odds by 0.67/0.08 = 8.4, "no dust" by 0.33/0.92 = 0.36. For the 39 trees with dust, the mean p rises from 0.187 to 0.469. For the 198 without dust, it falls from 0.093 to 0.044. After both steps, 270 trees pass the rule.

#figure(image("/figures/report_tree_diagram.png", width: 92%),
  caption: [Tree diagram of the bore-dust check for T469810, the first tree of the check list. Left to right: hidden state, then observation, with branch probabilities and joint probability of each path. Bottom: both posteriors.]) <fig-tree>

*Tree diagram* (@fig-tree). T469810 is a large tree (71 cm, V = CHF 886.8) with `p_model` = 0.596 and `p_prior` = 0.124. Its break-even probability is 80 / (0.57 × 886.8 + 130) = 0.126, just above its p, so today it is left standing. Dust is found with probability 0.083 + 0.070 = 0.153. Then p = 0.083/0.153 = 0.542 and the tree is felled. With no dust, p = 0.048 and leaving it is clearly right.

*Is the assumption plausible?* Step 2 assumes that the result depends only on whether the tree is infested. This is doubtful. Rain washes bore dust away, so sensitivity depends on the weather before the check. Crews differ in experience. Thick, rough bark on old trees hides dust, and early infestations produce little of it. Our check list favours large, valuable trees, exactly where sensitivity may be lower than 0.67. Then "no dust" is weaker evidence than we assume, and their p after a negative check is too low.

#disc[Bayes' rule in odds form shows the effect of each step as one factor (×0.096, ×8.4, ×0.36), which made the corrections easy to check. We are least sure about Step 1. It assumes that the forester chose trees at random within each group, but the inspected trees cluster at the north and south edges and at low altitude (Section 2).]

= Decision and field checks

*Felling list.* We fell a tree if $p times (L times V + S) > F$, with L = 0.57, S = CHF 130 and F = CHF 80. 270 trees qualify, fewer than K = 351, so the crew limit does not bind. The *expected net saving is CHF 17,882* (CHF 39,482 − 270 × CHF 80). The break-even probability ranges from 0.10 for the most valuable trees to 0.55 for the smallest. The felled trees therefore have a median value of CHF 236 (district: CHF 97), and their p ranges from 0.15 to 0.96. 20 of them are on the list because dust was found.

#figure(
  table(columns: (auto, auto, auto, auto, auto), align: (left, right, right, right, right), column-gutter: 8pt,
    hl[], table.header([*Box*], [*Expected trees*], [*% of trees*], [*Expected loss (CHF)*], [*% of loss*]), hl[],
    [Fell, infested], [138.5], [3.8], [11,079], [18.0],
    [Fell, healthy], [131.5], [3.6], [10,521], [17.1],
    [Leave, infested], [195.4], [5.3], [39,830], [64.8],
    [Leave, healthy], [3,201.6], [87.3], [0], [0.0], hl[],
    [Total], [3,667.0], [100.0], [61,430], [100.0], hl[]),
  caption: [Expected-loss table of the felling list. Each tree counts with weight p as infested and 1 − p as healthy.],
) <tab-loss>

*Expected-loss table* (@tab-loss). The box *"leave, infested" holds 65% of the expected loss*. The 3,397 trees left standing each have a small p, but together they are expected to hold 195 infested trees. Each would cost CHF 130 + 0.57 V. We cannot find them: every one of these trees has p below its break-even point, so felling any of them would cost more than it saves on average. The two "fell" boxes are exactly 270 × F.

*Check list.* The value of a check is the expected loss of the better decision now (min of F and $p(L V + S)$), minus the expected loss of the better decision after the check. The second term weights the decisions after "dust found" and "no dust" by their probabilities, with p updated as in Task 4. A check is worth most when p is close to the break-even probability (the result can flip the decision) and when much is at stake (high V). The 60 chosen trees have p between 0.73 and 1.26 times their break-even probability, and a median V of CHF 305. 29 of them are on the felling list (a "no dust" would remove them) and 31 are not (a "dust found" would add them). For T469810 (@fig-tree) the value is 78.76 − (0.153 × 80 + 0.847 × 30.69) = CHF 40.52.

#figure(image("/figures/report_decision_map.png", width: 88%),
  caption: [Felling list (red) and check list (blue circles) on the district map. Grey: trees left standing, darker = higher p.]) <fig-map>

#figure(
  table(columns: (auto,) * 6, column-gutter: 6pt, align: (left,) + (right,) * 5,
    hl[], table.header([*Scenario*], [*Felled*], [*Join*], [*Leave*], [*Net saving \ (CHF)*], [*Old list, new \ numbers (CHF)*]), hl[],
    [Base case], [270], [–], [–], [17,882], [–],
    [District share × 2 (0.17)], [351], [81], [0], [33,938], [31,026],
    [F × 1.5 (CHF 120)], [142], [0], [128], [10,167], [7,082], hl[]),
  caption: [What-if questions. One number changed, Task 4 and 5 redone, models not refitted, K = 351 kept. The last column is the saving of the base list judged with the new numbers. The tree IDs that join or leave are listed by `src/decision.py`.],
) <tab-whatif>

*What-if* (@tab-whatif). *Twice the district share* roughly doubles every tree's odds. 81 trees join, none leave, and the crew limit of 351 now binds. The expected saving almost doubles to CHF 33,938, so the crew capacity becomes the bottleneck. *A 50% higher F* raises every break-even probability. 128 trees with the smallest margin leave the list (median V CHF 154 and p 0.44, against CHF 296 and 0.61 for those that stay), none join, and the saving drops to CHF 10,167. In both cases, keeping the old list would lose about CHF 3,000 against the new optimal list.

#disc[The decision needs correct values of both p and V, not only a ranking: the break-even point changes by a factor of 5 between small and large trees. We are least sure about the district share. It comes from an aerial survey that could miss trees, and the what-if shows that it changes both the list and the saving more than any other number.]

= test/ compared with train/

We used `test/` once, after the pipeline was final. Models were fitted on `train/` and not changed afterwards. The test set has 180 felled and 200 inspected trees (49.0% infested) after cleaning.

#figure(
  table(columns: (auto, auto, auto, auto), align: (left, right, right, right), column-gutter: 6pt,
    hl[], table.header([*Number*], [*`train/`: mean ± SD*], [*`test/`*], [*Distance in SD*]), hl[],
    [Biomass RMSE], [108.7 ± 12.7 kg], [109.0 kg], [+0.03],
    [AUC], [0.875 ± 0.023], [0.914], [+1.71],
    [Log-loss], [0.453 ± 0.039], [0.374], [−2.04], hl[]),
  caption: [Test values against 10 × 5-fold CV on `train/` (50 folds; RepeatedKFold / RepeatedStratifiedKFold, seed 0). Biomass: log model + altitude. AUC and log-loss: logistic regression + neighbour share. Distance = (test − mean) / SD.],
) <tab-test>

The biomass RMSE matches almost exactly. The infestation model is *better* on `test/` than in CV, and its log-loss lies just over two SDs away. We think this comes from the neighbour feature. In CV, the neighbours of a validation tree come from 480 training trees. For a test tree they come from all 600 inspected trees, so the neighbour share is estimated from closer trees. The models without neighbours support this: the plain logistic regression lies within one SD on `test/` (AUC +0.81, log-loss −0.93 SD), while the kNN alone also improves strongly (log-loss −1.85 SD). So the CV numbers somewhat underestimate the final model, which was fitted on all 600 trees. With only 200 test trees, part of the gap may also be chance. A better test result does not point to a bug, which would make the test result worse.

= Limitations

- *Extrapolated biomass.* 10% of the trees, holding 32% of the value, lie beyond the largest felled tree. Big trees also have the lowest break-even probability, so they dominate both lists: T469810, first on the check list, is 71 cm thick. _Next:_ weigh a few felled trees above 50 cm.
- *Unrepresentative sample.* The inspected trees cluster at the district edges and at low altitude. Calibration holds only for trees like them, and Step 1 assumes random selection within each group. _Next:_ inspect trees in the central and eastern part.
- *Fixed numbers from outside.* The district share (aerial survey) and the bore-dust sensitivity are treated as exact, yet the what-if shows the result depends strongly on the district share, and the sensitivity probably varies with weather and bark (Section 6).
- *Cleaning rules.* The factor-10 thresholds (10, 60 and 100) and the per-file height fit are tuned to `train/`. A new kind of error, or a real 9 cm tree, would be handled wrongly. Rows with an unknown category are dropped, which would remove a tree from the felling list.
- *Selection on the same data.* k = 66, the distance weights and `altitude_m` were chosen by CV on the trees used to evaluate them, so the CV scores are slightly optimistic. Exp of a log prediction estimates the median biomass, which underestimates the mean by about 1.2%.
- *No spatial or temporal dynamics.* The model does not know where beetles will fly next. A tree next to many felled infested trees keeps its p.

= AI use

_[To be completed by the team. Draft:]_ We used the Cursor AI assistant for: explaining class concepts while planning (cross-validation, regularisation, Bayes' rule in odds form); drafting and debugging Python code for cleaning, models and plots, which we reviewed and changed step by step; checking numbers in our notes against the code output; making the report figures at print size; and drafting parts of the report text, which we edited. All modelling decisions are ours and are written down in our project notes together with the evidence that led to them.
