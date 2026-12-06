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

### Amendment 1 (2026-12-05 15:52 PST). Written before any BRSET image has been recoloured, before any RPS has been computed and before any Paper C notebook has run. Only the code mock tests (synthetic images) had been run.
Reason: the mock test of the recolouring code on a synthetic fundus showed that the optical melanin direction mostly lowers lightness and moves (a*, b*) only slightly, and RPS uses only (a*, b*). Setting melanin magnitudes as "+k SD of RPS" could therefore need unrealistically large densities, and RPS was not even monotone in density on the synthetic image. Magnitudes are moved to a quantity the optical model controls directly. Changes:
1. **Melanin magnitudes:** directions and magnitudes are defined in log linear background RGB (log of the mean linear background colour, background mask as in Section 5). Let u_mel be the melanin log-density direction with its equal-gain part removed (made orthogonal to (1,1,1)) and normalised. For the 300 P0 images, p_i = projection of each image's log background colour on u_mel (sign: positive = more melanin). M1, M2, M3 use the density d0 whose projection equals +1, +2, +3 SD of p_i. Using only the chromatic part keeps overall exposure differences between photos out of the calibration; the darkening that melanin causes comes along automatically with d0.
2. **Lens magnitude:** same construction on the lens direction: s is set so the chromatic projection equals the mean (age >= 70) minus mean (age <= 40) difference of p_lens within camera (camera-weighted average). If <= 0, s = 1.
3. **Empirical condition E always included (9 conditions per image instead of 8):** per-channel log transmittance = mean log background colour of the highest RPS tertile minus the lowest RPS tertile among the 300 P0 images, computed within camera and averaged with camera weights (full vector, including any lightness difference). Matched noise for channels with t < 1. The contingency "E2 only if cosine < 0.8" is replaced by always running E; the cosine between E and the melanin direction is still reported.
4. **Manipulation checks (pilot pass criterion 1 replaced):** (a) the median RPS shift of M3 is reported in units of P0 RPS SD with its sign (expected toward the more pigmented end, defined by lower background L*); (b) for E, the median RPS shift should be within plus or minus 25% of the observed high-minus-low tertile RPS difference. Failing (b) is a technical failure; (a) is reported whatever its value.
5. **Implementation details fixed now:** JPEG quality 95 with 4:4:4 chroma (no subsampling) for every condition including P0; noise parameters (a, b) are fitted per channel on flat patches pooled across the 50 pilot P0 images (a single image has too narrow a brightness range to separate a and b); stage 1 runs AutoMorph on P0 of all 300 images first (needed for RPS, the frozen PCA and calibration), stage 2 creates and runs the recoloured pilot copies.
6. GPU budget with 9 conditions: pilot = 300 P0 + 50 x 8 = 700 inputs (about 2.4 GPU-h at 12.3 s); full B adds 250 x 8 = 2,000 inputs (about 6.8 GPU-h).

### Amendment 2 (2026-12-05 16:13 PST). Written before any BRSET image has been recoloured or segmented for Paper C. Only mock tests on synthetic images had been run.
Reason: the full mock test of the pilot notebook (synthetic fundus images, AutoMorph replaced by a stub) found three implementation problems and one invalid check.
1. **Noise estimator:** the patch-variance estimator in v1 confused image structure with noise (on synthetic data it put most of the variance into b). Replaced by a residual estimator: per 8 x 8 patch, the variance of (pixel minus its 3 x 3 local mean) x 9/8, using the flattest decile of patches (lowest variance of a 5 x 5 smoothed copy) inside the FOV, pooled over the 50 pilot originals, then var = a L + b fitted per channel. On synthetic images without JPEG it recovers a within 3%; JPEG q95 lowers the estimate, so the added noise remains a lower bound (as already stated).
2. **Noise only inside the field of view:** added noise is multiplied by the FOV mask (original luminance above sRGB level 15), so the black border stays black. Without this, the border becomes noisy, which changes AutoMorph's crop and the RPS background mask.
3. **FOV restriction in colour statistics:** the RPS background mask is intersected with sRGB mean > 15 for every condition, including P0. The original RPS code relies on the 0.5th grey percentile to drop the black border, which fails as soon as any noise is present.
4. **Manipulation check (b) replaced:** RPS is not invariant to lightness (CIELAB a* and b* shrink when an image is darkened, so gain-only darkening moved RPS by several SD in the mock test) and it is shifted by added noise. A ±25% RPS criterion therefore does not test whether the recolouring worked. New check (b): for E and M3, the median change in log mean linear background colour (P0 masks, FOV-restricted) must be within 10% of the intended log transmittance per channel (or 0.02 absolute). RPS and L* shifts are reported for every condition as descriptive results, including how much RPS moves under gain-only (G3) and hue-only (H3) changes.


### Amendment 3 (2026-12-05 17:26 PST). Written before any AutoMorph feature (M3) of any Paper C image exists. PC01 (segmentation of P0 and the pilot recoloured copies) is still running; nothing from it has been seen.
Analysis details that Sections 6 and 10 left open, fixed now:
1. Feature values outside the plausibility bounds already used for the margins (median plus or minus 5 robust SD, i.e. 5 x 1.4826 x MAD, over the 2,425 Paper B originals) are set to missing in every condition before deltas are formed. An analysis without bounds is reported as a sensitivity analysis.
2. Bootstrap p-value for "CI excludes 0": two-sided p = 2 x min(share of resampled mean deltas <= 0, share >= 0); Holm is applied to these across the 5 primary targets within each contrast.
3. ICC(P0, c) is ICC(2,1), two-way random effects, absolute agreement, single measurement.
4. Dose response: least-squares slope of per-image delta on the step number (1, 2, 3 for M1, M2, M3; each step = 1 SD of the chromatic melanin projection, Amendment 1), reported per target and divided by m_rep.
5. Secondary targets are classified with the same rule but without Holm, and labelled "unadjusted".


### Amendment 4 (2026-12-05 19:08 PST). Written after the PC01 pilot (colour statistics, AutoMorph quality grades and segmentation counts seen) and before any AutoMorph feature (M3) of any Paper C image exists.
Reason: the pilot showed that the optical melanin model does not describe pigmentation in BRSET. (1) In chromaticity, the observed high-minus-low RPS tertile direction (E) is opposite to the melanin direction (cosine -0.9999): more pigmented BRSET fundi lose red relative to blue, while the uniform double-pass absorber of Section 6 removes blue most. A likely reason is that RPE/choroidal melanin lies behind the neural retina and mainly removes deep red reflectance. (2) The calibrated magnitudes were far outside the observed range: M3 lowered background L* by 34.0 (the whole low-to-high RPS tertile difference is 12.1) and luminance to 0.11. (3) RPS moved more under gain-only darkening (G3, +2.66 SD) than under M3 (+1.92 SD), and in the opposite direction under hue-only M3 (H3, -1.65 SD): RPS tracks lightness strongly. (4) The fitted noise model is tiny (a about 3e-6, b about 0), so the noise-only control changes almost nothing.
Changes (the hypotheses, targets, margins, statistics and Amendment 3 are otherwise unchanged):
1. **Conditions for the full run (8 recoloured copies of each of the 300 experiment-B images, including the 50 pilot images):** E05, E10, E15 = the empirical direction E (PC01 calibration, frozen) at 0.5x, 1x and 1.5x its log transmittance (1x = observed within-camera high-minus-low RPS tertile difference); EG = gain only, equal transmittance on all channels with the same mean FOV luminance as E10 (per image); EH = hue only, E10 transmittance divided by that gain, no added noise; NE = noise only, the noise added in E10; LY = lens yellowing as calibrated in PC01; MR = the optical melanin direction of Section 6 at a realistic strength, d0 set so that its luminance factor on the P0 mean background colour equals E10's (median over the 300 P0 images). Seeds as in PC01. P0 segmentations from PC01 stage 1 are the reference.
2. **Contrasts:** K1 pigmentation = E10 - P0; K2 gain only = EG - P0; K3 hue only = EH - P0; K4 noise only = NE - P0. Secondary: LY - P0; MR - P0 (theory-based melanin model at matched darkening); dose response over E05, E10, E15 (slope per 0.5x step). H-bin, H-AV and H-mel (renamed H-pig) are evaluated exactly as in Section 6 with these contrasts.
3. **Pilot conditions (M1, M2, M3, LY, G3, H3, N3, E on 50 images) are reported separately** as the pilot, including the failure of the optical melanin model; they are not pooled with the full run. Their M3 features (PC02) are descriptive only.
4. **Experiment G** sensitivities are estimated over E05, E10, E15, EG, EH, LY and MR, with NE as the noise-only reference. Because RPS tracks lightness, G uses L* and the chromatic projection on E (log background colour, mean removed) as the two appearance variables, not RPS.
5. **Experiment C and reporting additions (from a field-norms review, fixed before any experiment-C result is seen):** Bland-Altman analysis (bias and limits of agreement, with error vs magnitude checked) of AutoMorph minus manual for each feature; signed error regressed on RPS, on L* and on the E projection; precision and IoU reported with Dice, sensitivity and specificity; DR HAGIS (if used) counts images 24 and 32 once and is described as AutoMorph's previous external test set; for experiment B, an end-to-end secondary analysis that excludes copies AutoMorph grades as reject, and per-condition counts of missing values per biomarker; equivalence results are also reported with 90% CIs (two one-sided tests).
