# Paper C pre-registration

**Title (working):** Biology or Measurement? How Fundus Pigmentation Affects AI-Derived Retinal Vascular Biomarkers
**Author:** Samarth Mishra (independent researcher)
**Version 1, written 2026-12-05 15:49 PST, before any recoloured image has been created and before any pigment score (RPS) has been computed.**

## 0. What has and has not been seen
- Seen (from Paper B, which will not be published on its own): AutoMorph measurements on 2,425 original BRSET images and the 145-image repeatability set (JPEG re-encode, horizontal flip, 3 degree rotation). These were analysed only as probe targets, never against colour or pigmentation.
- Seen: AutoMorph source code at commit 9a953e5 (see the experiment log, OC1). The hypotheses below were written after reading the code and are mechanistic predictions from it.
- Not seen: any RPS value, any recoloured image, any AutoMorph output on a recoloured image, any FIVES or DR HAGIS result.

## 1. Questions
1. **Sensitivity (experiment B):** when only fundus colour changes and the vessels stay fixed, do AutoMorph's vessel measurements change, and by how much relative to AutoMorph's own repeatability and to the spread between people?
2. **Real-world error (experiment C):** does AutoMorph's error against manual vessel tracing change with natural pigmentation, on images it was not trained on?
3. **Consequences (experiment G):** is the measured sensitivity large enough to change vessel-disease associations or a comparison between populations that differ in fundus colour?

## 2. Hypotheses (two-sided tests; directions stated only as predictions)
From the released code (log OC1): the binary vessel network standardises each colour channel of each image (z-score over pixels with red > 40), which cancels channel gains; the artery/vein network multiplies each channel by its own standard deviation and uses fixed BatchNorm statistics, so a channel darkened by factor k reaches it at about k squared.
- **H-bin:** measurements from the binary vessel map (vessel density, fractal dimension, mean width) change little under pure colour or brightness change (gain-only and hue-only conditions). Prediction: within the equivalence margin.
- **H-AV:** measurements from the artery/vein maps (arteriolar width, venular width) change under darkening even with no hue change (gain-only condition). Prediction: outside the equivalence margin.
- **H-mel:** under the full melanin condition, the A/V family changes more than the binary family.
These are predictions. Results are reported whatever their direction, and a null result for H-AV is reported as such.

## 3. Data
- **BRSET v1.0.1** (PhysioNet; Canon CR-2 and Nikon NF5050; macula-centred). Experiment B sample: the first 300 images, in the fixed Paper B analysis order (adequate-quality superset, `sample(n=6000, random_state=2026)`, first 2,500, the 2,425 with AutoMorph macula-centred features), that have all five primary targets non-missing. Pilot = the first 50 of these 300.
- **FIVES** (800 images, 200 each normal, AMD, DR, glaucoma; manual vessel masks) and **DR HAGIS** (40 images; manual vessel masks) for experiment C. DR HAGIS is used only if the AutoMorph paper confirms it was not in AutoMorph's training data; otherwise it is reported as supplementary with the overlap disclosed. CHASE_DB1 (in AutoMorph training) is supplementary only.
- No per-image BRSET data leaves Kaggle or is posted publicly (PhysioNet DUA).

## 4. Measurements
- AutoMorph commit 9a953e5, default settings, macula-centred whole-image features (M3). For recoloured copies, M2 and M3 are run on every copy whatever its M1 quality grade; the grade is recorded as a separate outcome.
- **Primary targets (5), in two families:**
  - Binary-vessel family: `Vessel_density`, `Fractal_dimension`, `Average_width`.
  - Artery/vein family: `Artery_Average_width`, `Vein_Average_width`.
- **Secondary targets:** `Artery_Distance_tortuosity`, `Vein_Distance_tortuosity`, `Artery_Fractal_dimension`, `Vein_Fractal_dimension`, `CRAE_Knudtson_zone_b`, `CRVE_Knudtson_zone_b`, AutoMorph M1 grade (good/usable/reject).
- Outlier rule as in Paper B: values beyond median plus or minus 5 scaled MAD (computed on originals) are treated as measurement failures.
- Widths stay in AutoMorph pixel units (every comparison in B is within an image). No unit conversion is needed for B or G.

## 5. Pigment score (RPS)
- Code: uw-biomedical-ml/retinal-pigmentation-score (Rajesh et al. 2025). Median CIE Lab of the retinal background after masking vessels and disc; RPS = first principal component of (a, b).
- The PCA is fitted **once** on the pipeline-control copies (P0) of the 300 BRSET experiment-B images and then **frozen** for every condition and every dataset (BRSET, FIVES, DR HAGIS).
- For every recoloured copy, the background mask is taken from that image's P0 AutoMorph masks (anatomy is identical), so segmentation changes cannot leak into the pigment score.
- Because RPS ignores lightness L, each image is also described by its median background L* (same mask). G uses both.

## 6. Experiment B: recolouring with anatomy fixed
**Pipeline (all conditions, including the control):** decode the original JPEG; convert sRGB to linear RGB; apply per-channel transmittance T = (T_R, T_G, T_B); add signal-dependent noise; convert back to sRGB; round to 8 bits; save as JPEG quality 95. Effective channel wavelengths are taken as the dominant wavelengths of the sRGB primaries: R 611 nm, G 549 nm, B 464 nm.

**Colour directions (fixed now):**
- Melanin: optical density proportional to (lambda / 500 nm)^-3.48 (melanin absorption spectrum, Jacques 2013), applied as a double pass, so T_c = 10^(-2 D0 (lambda_c/500)^-3.48); relative densities R : G : B = 0.498 : 0.722 : 1.297.
- Lens yellowing: lens optical density template of Stockman, MacLeod and Johnson (1993) / Wyszecki and Stiles (1982) (CVRL `lenssmj.csv`, linearly interpolated: 0.217 at 464 nm, 0.082 at 549 nm, 0.020 at 611 nm), double pass, scaled by a factor s.

**Magnitudes (calibrated on original-image colour only, before any recoloured image is segmented):**
- Melanin D0 for M1, M2, M3 is set so that the median RPS of the 50 pilot P0 images shifts by +1, +2 and +3 SD of the RPS distribution of the 300 P0 images (sign: toward the more pigmented end, defined as the end with lower background L*).
- Lens factor s for LY is set so that the shift equals the observed difference in mean log linear background colour between BRSET images with age >= 70 and age <= 40 (same camera, within the 300 P0 images), projected onto the lens direction. If that projection is <= 0, s = 1.
- Empirical check (reported, pre-specified contingency): the cosine between the melanin direction (in log linear RGB) and the observed high-minus-low RPS tertile background colour difference (within camera) among the 300 P0 images. If the cosine is below 0.8, one extra condition "E2" (empirical direction, magnitude +2 SD RPS) is added to the full run before any recoloured image is analysed.

**Noise model:** Poisson-Gaussian in linear units, var(L) = a L + b, with (a, b) estimated from flat background patches (8 x 8, lowest-gradient decile) of the 50 pilot P0 images. For a channel darkened by t, the added variance is a L t (1 - t) + b (1 - t^2), so the output has the noise a darker capture would have. JPEG smoothing makes this an underestimate; that is stated as a limitation.

**Conditions (8 per image):**
| Code | Description |
|---|---|
| P0 | pipeline control: T = (1,1,1), no added noise (re-encode only); reference for every contrast |
| M1, M2, M3 | melanin at +1, +2, +3 SD RPS, with matched noise |
| LY | lens yellowing, with matched noise |
| G3 | gain only: equal T on all channels, chosen so mean background luminance equals M3's; matched noise |
| H3 | hue only: M3 transmittance divided by its luminance factor, so mean luminance equals P0; no added noise; fraction of clipped pixels reported |
| N3 | noise only: T = (1,1,1) plus the noise added in M3 |

**Outcomes per image i, condition c, target y:** delta = y(i,c) - y(i,P0). Summaries: mean delta with 95% bootstrap CI; delta in units of the between-person SD of y over the 2,425 Paper B originals; ICC(P0, c); share of images with |delta| above the repeatability SD; change in M1 grade.

**Equivalence margins (computed from Paper B data with a fixed formula, before any recoloured output):**
- Primary margin m_rep(y): repeatability SD from the 145-image Paper B set = SD of (perturbed minus original) pooled over the three perturbations, divided by sqrt(2).
- Secondary margin m_bio(y): 0.2 x between-person SD of y over the 2,425 originals.

**Contrasts and decision rules:**
- K1 melanin (M3 - P0), K2 gain only (G3 - P0), K3 hue only (H3 - P0), K4 noise only (N3 - P0). Secondary: LY - P0, and dose response over M1, M2, M3 (slope of delta on RPS shift).
- For each contrast and primary target: **robust** if the 95% CI lies within plus or minus m_rep; **sensitive** if the CI excludes 0 (Holm-adjusted across the 5 primary targets within the contrast) and |mean delta| > m_rep; otherwise **inconclusive**. Also reported against m_bio.
- H-bin is supported if all three binary-family targets are robust under K2 and K3. H-AV is supported if at least one A/V target is sensitive under K2. H-mel is supported if the mean |delta| / m_rep is larger for the A/V family than the binary family under K1 (paired bootstrap CI above 0).

**Pilot rule (50 images):** the pilot checks the pipeline and timings, and does not decide whether to continue. Technical pass criteria: (1) RPS shift of M3 within plus or minus 25% of the +3 SD target; (2) AutoMorph produces features for at least 80% of recoloured copies; (3) GPU time per input within 1.5x of 12.3 s. If all pass and nothing in this protocol changes, the 50 pilot images are part of the 300. If anything changes, the change is logged as an amendment before the remaining 250 are run, and the pilot images are reported separately. Framing rule (from the original plan): if no primary target is sensitive in any contrast in the full run, the paper is written as an equivalence (robustness) study.

## 7. Experiment C: manual tracing across natural pigmentation
- RPS (frozen BRSET PCA) and background L* for each FIVES and DR HAGIS image.
- AutoMorph binary vessel map vs manual mask at AutoMorph's output resolution (manual mask resized with nearest neighbour): Dice, sensitivity, specificity. Feature error: vessel density and fractal dimension from the AutoMorph map minus the same features computed by the same M3 code on the manual mask.
- Association of each error with RPS and with L*: linear regression adjusted for dataset and, in FIVES, disease category; patient-clustered bootstrap CI. Spearman correlations reported.
- **Confirmatory only if** the SD of RPS in FIVES is at least 0.5 x the SD of RPS in the 300 BRSET P0 images; otherwise C is reported as exploratory.
- The artery/vein family cannot be tested in C: no public A/V-labelled dataset outside AutoMorph's training data is available to us. Stated as a limitation.

## 8. Experiment G: consequences for conclusions
- Sensitivity model from B: for each primary target, regress delta on (delta L*, delta RPS) over all colour conditions (M1, M2, M3, LY, G3, H3), with N3 as the noise-only reference. This gives per-unit sensitivities to lightness and to pigment colour.
- Apply the sensitivities to each of the 2,425 BRSET originals' own L* and RPS (relative to the sample median) to obtain a colour-bias estimate per image. This uses the experimentally measured sensitivity, not an observational regression on RPS, so real biology is not removed.
- Associations (linear regression of each primary target on age, sex, diabetes, any DR, hypertension, camera): compare coefficients and 95% CIs with and without subtracting the colour-bias estimate. Hypertension = 1 if `comorbidities` contains "hypertension" (case-insensitive), 0 if the field is present without it, missing if empty.
- Two-population comparison: lowest vs highest RPS tertile. Report the observed difference in each target and the part predicted by the colour-bias estimate, with CIs.
- Interpretation uses changes in coefficients and CIs, not p-values.

## 9. Supporting analyses
- **A:** RPS and L* against each target across the 2,425 originals, adjusted for age, sex, diabetes, camera (descriptive; not novel on its own).
- **Quality:** share of originals graded reject by RPS tertile (all 2,500 Paper B analysis images), and grade change under recolouring.
- **Optional (only if time allows, labelled exploratory):** D (which AutoMorph module drives the change, by swapping in P0 masks), E (repeat B with another vessel tool), F (a correction method).

## 10. Statistics
Patient-clustered bootstrap, 2,000 resamples, seed 11, same resamples across conditions so contrasts are paired. Holm correction across the 5 primary targets within each contrast. Python with NumPy, pandas, scikit-learn; versions logged at run time.

## 11. Limitations stated in advance
Recolouring is not real melanin: it cannot add or remove choroidal tessellation or change light scattering. Effective camera wavelengths are approximations. The noise model is a lower bound. One country, two cameras, macula-centred photos. FIVES may have a narrow pigment range. The A/V family is tested only in B. A null result does not show that pigment-linked differences in published studies are biological.

## 12. Amendments
Any change after this version is added below with date, time and reason, before the data it affects are analysed.
