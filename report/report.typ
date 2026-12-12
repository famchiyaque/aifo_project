// Report, AIFo HS2026 mini-project, team 13.
// Build (from team13/):  uv run --no-project --with typst python report/build.py
// Figures come from src/report_timber.py and src/report_figures.py (made at 16 cm width, text >= 10 pt).

#set document(title: "Which spruces should be felled? Team 13")
#set page(paper: "a4", margin: (x: 2.5cm, y: 2.2cm), numbering: "1")
#set text(size: 12pt, font: "New Computer Modern", lang: "en")
#set par(justify: true, leading: 0.52em, spacing: 0.62em)
#set heading(numbering: "1.")
#show heading.where(level: 1): it => { place.flush(); block(above: 0.85em, below: 0.45em, text(size: 14pt, it)) }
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
  AIFo HS2026 graded mini-project · Team 13 · Andre Agle, Gian-Nicola Marciello
]

= Recommendation

*Fell 270 trees* (column `fell` in `felling_list.csv`). Only 270 trees pass the felling rule, so the crew limit of 351 is not reached. The list has an *expected net saving of CHF 17,882*: the felled trees would cause an expected loss of CHF 39,482 if they stayed standing, and felling them costs 270 × CHF 80 = CHF 21,600. *The trees left standing still carry an expected loss of CHF 39,830*, from about 195 infested trees that we cannot identify. Each of them has a probability below its break-even point, so felling it would cost more than it saves on average. Most fellings lie in two clusters in the south and along the northern edge of the district (@fig-map).

*Check these 60 trees for bore dust next* (`check_list.csv`, led by T469810, T262450 and T391553). They are mostly valuable trees (median value CHF 305 against CHF 97 for the district) whose probability is close to their break-even point, so a check result is likely to change the decision. Together the checks are worth an expected CHF 1,892. The largest uncertainty is the district share of 8.5% from the aerial survey. If it were twice as high, the crew limit would be reached and the expected saving would almost double (@tab-whatif).

= Exploratory data analysis

We started from the raw `train/` files: 3,780 district trees, 557 felled trees and 618 inspected trees. Several crews and surveys collected them, so we expected data problems. This section records what we found before any repair.

*Diameter and height.* Histograms of the raw district file (@fig-raw-hist) are dominated by a bulk of ordinary trees, but a few values sit far to the right: diameters up to 532 cm and heights up to 347 m. After those extremes the next values sit near 78 cm and 50 m, so the extremes are separated from the bulk by a wide gap. The height histogram also has a spike at 0 (155 trees in the district file alone), and 363 heights are empty. The same pattern appears in the felled file (one diameter of 446 cm, one height of 307 m, 32 zeros, 47 missing) and in the inspected file. A few trees are recorded the other way, at 2–5 cm or 2–3 m, on trees whose other measurement is ordinary. We read both kinds as unit or decimal mistakes, not as real giant or dwarf trees.

#figure(image("/figures/report_eda_raw_histograms.png", width: 100%), placement: none,
  caption: [Raw `district_trees.csv`: histograms of diameter and height. The dashed line marks 100 cm / 60 m. The height panel also shows the spike at 0 and the missing count.]) <fig-raw-hist>

*Categories.* Aspect appears under eleven spellings of the same four directions: S, SÜD, Süd, south, "s ", W, West, Westen, "w ", N and E. Crew (A–D), survey batch (1–4) and the yes/no label for infestation already use one spelling each. Bore dust in the district file is "found", "not found", or empty (3,535 empty cells out of 3,780). Empty means the tree was not checked, so it is not a measurement error.

*Duplicates.* 113 district rows, 17 felled rows and 18 inspected rows repeat a `tree_id`. All of these are exact copies of another row.

*What else the data show.* Among the inspected trees, 304 are labelled infested and 314 healthy. On the map (@fig-mapcorr, left) the infested trees are not spread evenly: they cluster in the south and along the northern edge. Site properties overlap strongly (@fig-mapcorr, right): altitude with spruce share (0.70) and with water deficit (−0.65), and north with spruce share (0.63). Diameter and height move together (0.93). Compared with healthy trees, the infested ones sit lower, on drier sites and in somewhat larger trees, and fewer of them face west (@fig-box). Infested shares by crew (45–56%) and survey batch (47–52%) look similar, so there is no obvious collection bias by crew or batch.

#figure(image("/figures/report_eda_map_corr.png", width: 100%), placement: none,
  caption: [Left: inspected trees on the district map (grey: district trees; green: healthy; red: infested). Right: correlations between the numeric columns of the inspected trees (values shown where |r| ≥ 0.4).]) <fig-mapcorr>

#figure(image("/figures/report_eda_boxplots.png", width: 92%), placement: none,
  caption: [Tree and site properties of the inspected trees, healthy vs. infested ("inf."). Bottom right: share of infested trees per aspect. Drawn after cleaning so that the axes are not warped by the outliers of @fig-raw-hist.]) <fig-box>

= Data problems and cleaning

For each problem above we chose a repair that can run on any new file with the same columns. The order is: one spelling for every category; repair unit mistakes; mark remaining impossible values and placeholders as missing; remove duplicate rows; estimate the holes that are left.

*Categories.* Aspect is reduced to its first letter and mapped to north, east, south or west. Crew stays as A–D, survey batch as 1–4, and infestation as yes/no. A value outside these lists gets the most common value of its column, so that no tree disappears from the felling list (an unclear infestation label drops the inspected row); `train/` and `test/` have no such values. Empty bore dust stays empty: it means "not checked".

*Unit mistakes.* Diameter above 100 cm and height above 60 m are divided by 10. Diameter or height above 0 but below 10 is multiplied by 10. The cut-offs sit in the gap seen in @fig-raw-hist, not at a multiple of the standard deviation, because the extremes inflate the standard deviation themselves. Water deficit, spruce share and altitude have no second cluster, so they are not rescaled.

*Impossible values and placeholders.* A height of 0 is treated as missing, not as a real height. Values outside physical ranges (for example spruce share outside 0–100, or coordinates far from the district) also become missing.

*Duplicates.* For the same `tree_id`, and for the same place (east, north, altitude, aspect), we keep the copy with the most real measurements.

*Missing diameter and height.* Diameter and height predict each other well (correlation 0.93 on the inspected trees). A missing height is estimated from a straight line fitted on diameter, using only the trusted rows of that file. A missing diameter is estimated from height the same way. @fig-height shows the felled trees, which are the ones with a measured biomass: before cleaning, the heights of 0 and the one height of 2.7 m sit off the curve, and one tree at 307 m is outside the axis; after cleaning they sit with the other trees. If both diameter and height are unusable, the tree gets the mean of its five nearest neighbours by east and north. Any other numeric hole that is still open gets the column median. Biomass is never estimated, and empty bore dust stays empty.

#figure(image("/figures/report_clean_height_biomass.png", width: 100%), placement: none,
  caption: [Felled trees: biomass against height, on the same axes. Red: a recorded height of 0 (32 trees) or 2.7 m (one tree). One further tree, at 307 m and 877 kg, lies outside the axis. After cleaning those heights fall on the same curve. Trees with no recorded height (47) are absent from the left panel.]) <fig-height>

After these steps the three files have 3,667, 540 and 600 rows. Every cell that the later steps need holds a value, except bore dust, which stays empty for trees that were not checked.

*How uncertain are the estimates?* Estimating is not rare here. After removing duplicates, 505 of the 3,667 district trees (13.8%) have an estimated height, and so do 77 of the 540 felled trees and 79 of the 600 inspected trees. No diameter had to be estimated, and no tree lost both measurements. A further 33 district cells were repaired by a factor of 10. An estimated height is the value of a straight line, so it is on average right but wrong for the single tree: the residual SD of the line is 2.2 m (8% of the mean height of 26.4 m). The error reaches the biomass, because biomass grows with height to the power of about 1.1. We tested this on the felled trees. When the measured height of each validation tree is replaced by the line estimate, the cross-validated RMSE rises from 108.6 to 127.4 kg (+17%). The estimates also enter the fit, since 77 felled trees have an estimated height, and noise in an input tends to pull its fitted exponent down. A tree with an estimated height therefore has a clearly larger error in V and a less certain p than the others, but our lists treat it like the rest.

#disc[Height was the real problem in this data, not diameter: about one tree in seven has an estimated height, and diameter predicts it well but not exactly. We are least sure about replacing the height by the line. It hides the uncertainty, because the later models see the estimate as a measurement. The mean of the five nearest trees was never needed on these files, and we would trust it least, because neighbours differ in size.]

= Timber value

We fitted two linear regressions on the 540 felled trees. One uses the raw values, biomass on diameter and height. The other uses the logarithms, $log("biomass") = log a + b log d + c log h$, which is the power law $"biomass" = a d^b h^c$. Predictions from the log model go back through exp, so both errors are in kg. The training RMSE is 149.5 kg (26% of the mean biomass of 564 kg) for the raw model and 109.6 kg (19%) for the log model. The residual histograms (@fig-hist) show the difference: the log residuals pile up tightly around zero, and the raw residuals spread much wider.

#figure(image("/figures/report_timber_residual_hist.png", width: 100%), placement: none,
  caption: [Residuals (real − predicted, kg) of the two models on the 540 felled trees, same bins.]) <fig-hist>

#figure(image("/figures/report_timber_a_residuals.png", width: 100%), placement: none,
  caption: [Residuals (real − predicted, kg) of the raw model (left) and the log model (right) against diameter, on the 540 felled trees, same axes.]) <fig-resid>

Against diameter (@fig-resid) the raw residuals form a curve: the mean by diameter quarter is +71, −62, −82 and +72 kg, and the raw model predicts negative biomass for 34 trees. A straight line cannot follow growth that speeds up with size. The log residuals sit around zero, and their spread grows with size because the errors are roughly a constant percentage (14–17% in every quarter). The exponents, about 1.9 for diameter and 1.2 for height, are close to the 2 and 1 of a trunk volume $d^2 h$. Residuals show no pattern by crew, survey batch or aspect.

Adding one site property at a time does not clearly help (@fig-bc a). With 5-fold cross-validation, altitude and spruce share reach 109.7 kg against 110.6 kg without a site property, a gain below 1 kg, while the fold-to-fold SD is about 9 kg. Aspect makes the model worse (111.9 kg). We still keep altitude, because it has the lowest mean, but the choice is weak. The fitted model is $"biomass" = 0.0237 dot d^(1.957) dot h^(1.062) dot e^(-0.000217 dot "altitude")$.

The felled trees only cover diameters of 13.0–48.1 cm and heights of 13.4–39.7 m. Of the 3,667 district trees, 383 (10.4%) fall outside that box: 366 are thicker than 48.1 cm, up to 78.5 cm, and 106 are taller than 39.7 m. Those are the trees the model has to extrapolate for, and they are exactly where biomass grows fastest.

A random forest with the same inputs (diameter, height, altitude) was compared on the same folds: 10 repeats of 5-fold cross-validation, plus one run on the 180 held-out felled trees (@tab-bio). The log model's error is about a quarter of a baseline that predicts the mean biomass for every tree, and about 11 kg lower than the forest. The test trees give the same order and almost the same sizes. We chose the log model on the cross-validation; the test run only confirms it. The test trees also stop at 48.1 cm, so they cannot say which model is right for the thicker district trees.

#figure(
  placement: none,
  table(columns: (auto, auto, auto), align: (left, right, right),
    hl[], table.header([*Model*], [*CV RMSE (kg)*], [*Test RMSE (kg)*]), hl[],
    [Mean baseline], [401.9], [390.9],
    [Log model + altitude], [108.6], [109.0],
    [Random forest], [119.7], [121.6], hl[]),
  caption: [Biomass RMSE on unseen trees. CV: average of 10 runs of 5-fold CV on the 540 training trees. Test: 180 held-out felled trees.],
) <tab-bio>

#figure(image("/figures/report_timber_bc_site_extrapolation.png", width: 100%), placement: none,
  caption: [(a) 5-fold CV RMSE of the log model with one site property added; dots: the five folds, bars: SD over the folds, dashed: without a site property. (b) Predicted biomass of all 3,667 district trees against diameter, with the measured biomass of the felled trees. The models agree up to 48.1 cm and diverge after it.]) <fig-bc>

Inside the felled range the two models agree. Past the thickest felled tree they split (@fig-bc b). *The random forest does not extrapolate:* each of its leaves holds the average of felled trees it has seen, so for a tree thicker than any felled tree it can only return the average of the largest ones. It goes flat at about 1,700 kg. The log model keeps rising, past 6,000 kg. We trust the log model there: the power law has a physical meaning, and a 78 cm tree weighing the same as a 48 cm tree is not plausible. That is a judgement, not a measured error.

*Result.* With V = biomass × CHF 0.19/kg, the district holds 2,706,794 kg worth *CHF 514,291* (mean CHF 140 per tree, median CHF 97.5, range CHF 7.7–1,171). The 383 extrapolated trees carry CHF 165,008, 32.1% of the total. With the forest they would be worth CHF 117,171, about CHF 48,000 less (9% of the total). Inside the range the two totals agree (CHF 349,000 and 354,000). There the typical error is 109 kg, about CHF 21 per tree.

#disc[We learned that the power law fits far better than a straight line, and that a random forest cannot extrapolate: beyond 48.1 cm it stays flat at about 1,700 kg and would undervalue the thickest trees by about CHF 48,000. We are least sure about those 383 trees beyond the felled range: their biomass assumes the power law continues, they carry a third of the value, and neither the cross-validation nor the test trees can check them. The choice of altitude is also weak, since no site property gained more than the variation from fold to fold.]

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

We used `test/` once, after the pipeline was final (script `src/final_evaluation.py`). The models were fitted on all of `train/`, saved to `models/` and not changed afterwards. After cleaning, `test/` has 180 felled and 200 inspected trees (49.0% infested). On `train/` we repeated the 5-fold cross-validation 10 times (seeds 0–9, stratified folds for the classifier), which gives 50 folds. On `test/` each number was computed once.

#figure(
  table(columns: (auto, auto, auto, auto), align: (left, right, right, right), column-gutter: 6pt,
    hl[], table.header([*Number*], [*`train/`: mean ± SD (50 folds)*], [*`test/`*], [*Distance in SD*]), hl[],
    [Biomass RMSE], [108.6 ± 14.7 kg], [109.0 kg], [+0.0],
    [AUC], [0.875 ± 0.032], [0.914], [+1.2],
    [Log-loss], [0.454 ± 0.059], [0.374], [−1.4], hl[]),
  caption: [Test values against 10 × 5-fold CV on `train/`. Biomass: log model + altitude. AUC and log-loss: logistic regression + neighbour share (k = 66). SD over the 50 folds (n − 1). Distance = (test − mean) / SD.],
) <tab-test>

All three numbers lie within two SDs of the cross-validation mean, so nothing needs an explanation and we see no sign of a bug (a bug would more likely make `test/` worse). The biomass RMSE matches almost exactly. The infestation model is somewhat *better* on `test/` than in cross-validation. We see two possible reasons. First, `test/` has only 200 inspected trees, so its AUC and log-loss are noisy, and it may simply be an easier sample: the plain logistic regression and the kNN alone also improve (AUC +0.6 and +1.3 SD, log-loss −0.7 and −1.3 SD). Second, in cross-validation a validation tree has the neighbours of 480 training trees, while a test tree has those of all 600, so its neighbour share is based on closer trees. The data cannot separate the two. The final script also ran on `test/district_trees.csv` without any manual step: 3,666 trees (113 exact duplicates removed, as in `train/`), 291 trees to fell and 60 to check.

= Limitations

- *Extrapolated biomass.* 10% of the trees, holding 32% of the value, lie beyond the largest felled tree. Big trees also have the lowest break-even probability, so they dominate both lists: T469810, first on the check list, is 71 cm thick. _Next:_ weigh a few felled trees above 50 cm.
- *Unrepresentative sample.* The inspected trees cluster at the district edges and at low altitude. Calibration holds only for trees like them, and Step 1 assumes random selection within each group. _Next:_ inspect trees in the central and eastern part.
- *Fixed numbers from outside.* The district share (aerial survey) and the bore-dust sensitivity are treated as exact, yet the what-if shows the result depends strongly on the district share, and the sensitivity probably varies with weather and bark (Section 6).
- *Cleaning rules.* The factor-10 thresholds (10, 60 and 100) and the per-file height fit are tuned to `train/`. A new kind of error, or a real 9 cm tree, would be handled wrongly. About 14% of the heights are estimated from the diameter, which adds error to V and p of those trees that our lists do not show.
- *Selection on the same data.* k = 66, the distance weights and `altitude_m` were chosen by CV on the trees used to evaluate them, so the CV scores are slightly optimistic. Exp of a log prediction estimates the median biomass, which underestimates the mean by about 1.2%.
- *No spatial or temporal dynamics.* The model does not know where beetles will fly next. A tree next to many felled infested trees keeps its p.

= AI use

We used AI coding agents in Cursor. The code of the whole pipeline (cleaning, models, Bayes correction, decision rule, `predict.py`) and the figures were written by the agents, for speed and quality. The report text was also written with them, for its presentation. We went through the entire project step by step. We understand all parts of the code and the reasons behind every decision, and we can explain and defend them in the oral exam.
