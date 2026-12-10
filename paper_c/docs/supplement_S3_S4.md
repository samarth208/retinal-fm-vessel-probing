# Section S3. Supplementary Methods

Reference numbers in brackets refer to the reference list of the main article.

## S3.1. Recolouring Pipeline

Every condition, including the control, went through the same steps: decode the original JPEG; convert sRGB to linear RGB; multiply each channel by a channel gain T = (T\_R, T\_G, T\_B) (called a transmittance in the protocol and code, although E has a blue gain above 1); add signal-dependent noise inside the field of view only; convert back to sRGB and round to 8 bits; save as JPEG at quality 95 with 4:4:4 chroma.

**Noise.** Noise was modelled as Poisson–Gaussian, var(L) = aL + b, per channel. Parameters were estimated with a residual estimator on the flattest 8 × 8 patches of the 50 pilot originals. For a channel darkened by t, the added variance was aLt(1 − t) + b(1 − t²), which matches the noise of a darker capture. The fitted a was 2–3 × 10⁻⁶ and b was close to 0. JPEG compression of the originals hides sensor noise, so this is a lower bound.

**Empirical direction E.** E is the difference in mean log linear background colour between the highest and lowest RPS tertiles of the 300 control images, computed within camera and averaged with camera weights.

**Optically motivated models.** Melanin: optical density proportional to (λ/500 nm)^−3.48 [15], applied as a double pass at effective wavelengths of 611, 549 and 464 nm (the dominant wavelengths of the sRGB primaries); in the full run its strength (d0 = 0.183) was set so that its darkening matched E10 (luminance factor 0.603). Lens yellowing: the lens density template of Stockman, MacLeod and Johnson [16] (Colour & Vision Research Laboratory data file lenssmj.csv), double pass, scaled by s = 0.803, which matched the mean chromatic difference between participants aged ≥ 70 and ≤ 40 years on the Canon camera.

**Manipulation check and processing.** For E05, E10 and E15, the median achieved change in log background colour had to lie within 10% (or 0.02) of the intended log gain in every channel; shifts in RPS and L\* were reported for every condition. The median share of clipped pixels was at most 0.03% in every condition; the largest share in a single copy was 1.9% among colour-changed copies (EH) and 13.6% among noise-only copies (NE). M0 to M2 ran on Kaggle with two NVIDIA T4 GPUs (16.6 to 18.1 s per input per GPU); M3 ran on CPU.

## S3.2. Why the Two Families Were Expected to Differ

The binary vessel network standardises each colour channel of each image (z-score over pixels with red > 40), which cancels channel gains. The A/V networks instead multiply each mean-centred channel by its standard deviation before layers with fixed batch-normalisation statistics. For one colour channel x of the network input, with mean μ and standard deviation σ over the pixels used for normalisation, a gain k gives:

```latex
N_{\mathrm{bin}}(kx) = \frac{kx - k\mu}{k\sigma} = N_{\mathrm{bin}}(x), \qquad N_{\mathrm{AV}}(kx) = (kx - k\mu)\,k\sigma = k^{2}\,N_{\mathrm{AV}}(x)
```

This holds exactly only for a pure gain on the values the network receives, with the same pixels entering the normalisation and no clipping or quantisation. The channel gains act on linear RGB, whereas the networks receive gamma-encoded sRGB values, and darkening changes which pixels pass the red > 40 threshold. The realised scaling is therefore weaker than k², and the prediction is directional rather than quantitative.

## S3.3. Width Units, Appearance and Margins

**Width units.** AutoMorph computes each width as vessel area divided by skeleton length on its 912 × 912 working grid and multiplies it by Scale\_resolution = r × (2 × crop radius / 912) × 1000, where r is the image resolution in millimetres per pixel [13]. Without a user-supplied resolution file, r defaults to 0.008, which the documentation gives as an approximate value for one camera. Widths are therefore nominal micrometres whose scale depends on each image's pixel size.

**Appearance.** The RPS principal component analysis had loadings −0.660 and −0.751, with the sign set so that higher RPS is associated with a darker background. In the 300 control images, mean background L\* was 56.1, 50.1 and 44.0 in the low, middle and high RPS tertiles. For recoloured copies the background mask came from the image's own control segmentation.

**Plausibility bounds and margins.** Values outside the median ± 5 robust SD (1.4826 × MAD) of the 2,425 originals were treated as measurement failures and set to missing in every condition. m\_rep used 145 usable images among the first 150 of the analysis set, each processed as the original and as three copies (JPEG re-encoded at quality 95, flipped horizontally, rotated by 3°); it is the SD of (copy minus original), pooled over the three copies, divided by √2. The between-image SD used for m\_bio is the SD of each biomarker across the 2,425 originals within the plausibility bounds. Its unit is the image, not the patient, so it includes biological, image-acquisition and measurement variation and is not a measure of biological variation alone. The protocol called this quantity the between-person SD; that name was inaccurate and has been corrected here and in the main text. The preregistration document is unchanged, and the correction does not change any computation, margin, threshold or hypothesis decision.

## S3.4. Recolouring Experiment (B): Analysis Details

Two one-sided tests with 90% CIs, ICC(2,1) between control and condition, and the share of images with |δ| > m\_rep were reported for every contrast. The bootstrap p-value was two-sided, p = 2 × min(share of resampled means ≤ 0, share ≥ 0), and the same resamples were used for every condition: 2,000 patient-level resamples (seed 11; one image per patient), each keeping all conditions of an image together. The hypothesis tests were repeated without plausibility bounds, end to end excluding copies graded reject by M1, and with M1 grade change against the control as a separate outcome. The dose response was the least-squares slope of δ on step number, per 0.5× step. The complete outputs for every contrast and biomarker, including the 90% CIs, equivalence tests, ICC(2,1), shares of images above m\_rep and all secondary biomarkers, are in the exact log of the experiment-B analysis run (results/pc06\_v1/pc06\_v1\_log\_clean.txt in the project repository); the exact output of every other run is in the same results folder.

## S3.5. Association Analysis (G): Analysis Details

**Sensitivity model.** δ was regressed on the change in background L\* and the change in the hue projection h (Section 2.4; called proj\_E in the code and logs), both measured on the same control background pixels, over all 2,400 recoloured copies (E05, E10, E15, EG, EH, LY, MR and NE), with NE anchoring the intercept as the noise-only reference.

**Covariates.** Hypertension followed a pre-registered rule: 1 if the free-text comorbidity field contained "hypertension", 0 if the field was filled without it, missing if empty. Tertiles were cut across all originals; for each, the observed high-minus-low difference in means and the part predicted by the bias were reported.

**Transfer check.** The supporting analysis used 1,000 bootstrap replicates and regressed each biomarker on L\*, RPS or h (per SD), one at a time.

**Transfer scenarios.** B\_hue = b\_H(h − median) and B\_light = b\_L(L\* − median). The association model is ordinary least squares on fixed complete cases, so each coefficient is exactly linear in λ. The λ grid was computed in steps of 0.01 and reported in steps of 0.05. The empirically informed λ was estimated in every bootstrap replicate as the L\* coefficient of a joint cross-sectional model of L\* and h (adjusted for age, sex, diabetes and camera) divided by b\_L, clipped to [0, 1]; because this model is joint, λ can differ from the single-variable transfer check. It treats the whole adjusted cross-sectional lightness association as artefact. λ is interpretable only where b\_L clearly differs from 0, which was the case for the A/V widths only. Full transfer had to reproduce the pre-registered coefficients exactly, as a built-in check.

**Width-scale analyses.** (1) For every recoloured copy, the ratio of its Scale\_resolution to its control's was computed, and every B contrast was recomputed with each copy rescaled to its control's scale, so the pre-registered margins still apply. (2) BRSET image sizes have no recorded field of view. Following disc-based scaling of retinal measurements [17], the optic disc diameter relative to the field-of-view diameter was compared between image-size groups using AutoMorph's disc masks, adjusted for age and sex, with Canon 2984 × 2304 as reference; uncorrected association models were refitted in both units, excluding the smallest image-size group or adjusting for image size. In FIVES, Scale\_resolution was checked against RPS and L\*. (3) Without the 63 images of 951 × 874 pixels, all analyses of experiment G were repeated unchanged, in AutoMorph units, excluding these images from the sensitivity model and from every association and tertile model.

## S3.6. Manual-Tracing Comparison (C): Analysis Details

Manual masks were aligned to AutoMorph's crop with AutoMorph's own preprocessing function (process\_without\_gb), which applies the identical crop and padding. Precision and IoU were derived from Dice and sensitivity. For biomarker agreement, the AutoMorph map and the manual mask went through identical steps: nearest-neighbour resizing to 912 × 912; the same AutoMorph optic disc map; AutoMorph's fragment filter (objects under 30 pixels removed) and skeletonisation; AutoMorph's disc-centre rule; and both unmodified whole-image M3 scripts. A/V placeholders were left empty. Background appearance used a mask built from the manual vessels and the AutoMorph disc, and RPS used the frozen BRSET principal component analysis. The pre-registered Spearman correlations of each error with RPS, L\* and h were also reported.

**Rejection by appearance (post hoc).** The reject grade was modelled by logistic regression on RPS, L\* and h (each per SD), without and with adjustment for disease category. The category-standardised reject probability by RPS tertile (tertiles cut across all 800 images) came from a logistic regression of reject on RPS tertile and disease category (main effects, no interaction); predicted probabilities were averaged over all 800 images, so each category had equal weight (200 images each), with 95% CIs from 2,000 image bootstrap replicates (seed 11). Equal-weight direct standardisation of the observed category-by-tertile shares, which does not assume the same tertile effect in every category, was the sensitivity check.

## S3.7. Software and Deviations from the Protocol

Analyses used Python 3.13 with NumPy 2.1.3 and pandas 2.3.3 (versions printed in the run logs), with scikit-learn, OpenCV, scikit-image, PyTorch and Matplotlib as preinstalled in the Kaggle Python environment in December 2026.

1. **DR HAGIS** was planned but not analysed, because no verified copy was available in the compute environment.
2. **Experiment C bootstrap** resampled images, not patients (no patient identifiers).
3. **Experiment C features.** The first FIVES run computed VD and FD with an in-house box-counting implementation. The pre-registered comparison using AutoMorph's own M3 on both maps was then run and is the primary analysis. The two error estimates correlated at r = 0.989 (VD) and 0.715 (FD).
4. **Experiment C quality gating.** The first run of the M1-exclusion analysis matched grades on full file paths and excluded no images. It was corrected by matching on file stems and rerun. No other result depended on M1.
5. **Experiment B** clustering was trivial, because the 300 images came from 300 patients.
6. **Width units.** The protocol described widths as AutoMorph pixel units and stated that no unit conversion was needed. AutoMorph's widths are nominal micrometres scaled by image size. No pre-registered computation changed, but this motivated the post hoc width-scale analyses.
7. **Low-resolution subgroup.** Experiment G was repeated post hoc without 63 low-resolution images. The pre-registered results on all 2,425 originals are reported unchanged.
8. **Quality grades in BRSET.** The supporting analysis of the share of BRSET originals graded reject by RPS tertile was not run. Quality grading by pigmentation was analysed in FIVES instead, where manual tracings allowed its consequences to be measured.

# Section S4. Supplementary Results

## S4.1. Recolouring Experiment (B)

In the two processing shards, E10 darkened the median background by −10.4 and −10.7 L\* and EG by −10.1 and −10.4 L\*. At the same darkening as E10, the melanin model gave larger A/V changes (−6.03 and −6.31 AU). The crop radius of a recoloured copy differed from its control in 43% (NE) to 78% (MR) of copies, but the mean scale ratio differed from 1 by about 0.1% or less in every condition (largest, −0.11% under MR). With each copy rescaled to its control's scale, E10 changed arteriolar and venular width by −2.99 and −4.71 AU, H-pig was 1.125 m\_rep (1.018 to 1.223), H-bin and H-AV were again supported, and venular width under EH changed from sensitive to inconclusive (+2.67 AU against an m\_rep of 2.76). Lens yellowing reduced both A/V widths by about 2.7 AU (sensitive for arteriolar, inconclusive for venular width). Per 0.5× step, the dose-response slope was −1.41 AU (arteriolar) and −2.37 AU (venular); binary-vessel slopes were close to 0.

**Secondary outcomes.** Unadjusted for multiplicity, A/V fractal dimension fell under E10 (−0.21 and −0.48 between-image SD), CRAE and CRVE fell by about 0.21 between-image SD (about 65 of 300 images available), and tortuosity was robust. The quality grade changed for 12.7% of images under E10 and 13.7% under EH, but for 1.3% under EG and 0.7% under NE.

**Table S4.** Dose response of A/V widths in experiment B: mean change from control (AU) under E05, E10 and E15, and classification against m\_rep.

| Condition | Arteriolar width (AU) | Venular width (AU) | Classification |
| --- | --- | --- | --- |
| E05 | −1.22 | −2.16 | Both robust |
| E10 | −2.99 | −4.72 | Both sensitive |
| E15 | −4.04 | −6.90 | Both sensitive |

## S4.2. Association Analysis (G)

The sensitivity model explained 40% (arteriolar) and 44% (venular) of the variance in A/V-width change across conditions. Under the pre-registered full transfer, vessel-density and fractal-dimension coefficients changed by less than 3.1% except camera (25% and 8%), and mean-width coefficients by up to 15% (camera 15%, diabetes 13%, any DR 10%). No binary-vessel conclusion changed: none of the binary-vessel camera coefficients had a 95% CI excluding 0, before or after correction. The L\* tertiles showed the same gap as the transfer check (predicted +11.3 and +14.3 AU, observed +1.7 and +2.6 AU). At the empirically informed λ, the camera coefficient changed by −1.31 AU (−2.50 to −0.40; arteriolar), or 19% of the uncorrected coefficient, and −1.98 AU (−3.46 to −0.75; venular), or 36%; the hue correction alone removed 12% to 13% of it. In the RPS tertiles of the full sample, VD and FD were higher in the highest-RPS third (+0.0029, 0.23 between-image SD; +0.0061, 0.15 between-image SD) in every scenario; the A/V differences at the empirically informed λ were −0.74 and −0.90 AU, with CIs including 0; under hue correction alone, the venular difference was −2.45 AU (−4.09 to −0.89), and its CI also excluded 0 at λ = 0.04 and 0.10; under full transfer, both A/V differences were positive (arteriolar +3.85 AU, 2.16 to 5.43; venular +3.92 AU, 2.21 to 5.57).

**Table S5.** Experimental sensitivities of A/V widths per unit of background L\* and per unit of h, from the sensitivity model fitted to the recoloured copies (95% CI).

| Biomarker | Per unit of L\* (AU) | Per unit of h (AU) |
| --- | --- | --- |
| Arteriolar width | 0.49 (0.46 to 0.52) | 2.24 (1.95 to 2.54) |
| Venular width | 0.63 (0.60 to 0.66) | 1.53 (1.21 to 1.86) |

**Table S6.** Paired change from the uncorrected coefficient (AU; 95% CI from the same bootstrap replicates), all 2,425 originals.

| Biomarker, covariate | Empirically informed λ (post hoc) | Full transfer (pre-registered) |
| --- | --- | --- |
| Arteriolar, age per 10 y | +0.19 (−0.01, 0.34) | −0.74 (−0.89, −0.58) |
| Arteriolar, female | +0.12 (−0.11, 0.32) | −0.31 (−0.79, 0.14) |
| Arteriolar, diabetes | +0.03 (−0.22, 0.32) | +0.68 (0.16, 1.17) |
| Arteriolar, Nikon camera | −1.31 (−2.50, −0.40) | −5.26 (−7.57, −3.06) |
| Venular, age per 10 y | −0.14 (−0.37, 0.09) | −1.10 (−1.31, −0.90) |
| Venular, female | −0.04 (−0.25, 0.15) | −0.47 (−1.06, 0.11) |
| Venular, diabetes | +0.25 (0.01, 0.53) | +0.80 (0.09, 1.42) |
| Venular, Nikon camera | −1.98 (−3.46, −0.75) | −6.19 (−8.99, −3.61) |

**Width scale.** Scale\_resolution ranged from 7.3 to 27.4 within Canon; its median was 21.4 (interquartile range 21.2 to 25.3) for Canon and 21.9 (21.5 to 22.5) for Nikon. The two large Canon groups were inside the pre-specified disc-ratio band. All 63 images of 951 × 874 pixels were complete cases. Without them, the two units agreed: arteriolar width narrowed by 0.7% to 1.0% of its mean per decade, venular width had no clear age association, neither width was associated with diabetes, and women had wider vessels. In standardised-grid units the subgroup shifted the age and diabetes coefficients in the opposite direction to AutoMorph units. Nikon images had wider A/V widths than Canon images in grid units with and without the subgroup (arteriolar +4.8% and +6.4% of the mean width, venular +5.6% and +6.1%; all CIs excluding 0); in AutoMorph units the camera CIs included 0 once the subgroup was excluded. The field-of-view difference between the main Nikon and Canon groups would make Nikon widths smaller, not larger, in grid units.

**Table S7.** BRSET originals by camera and image size. Disc ratio = relative optic disc diameter, adjusted for age and sex, divided by that of Canon 2984 × 2304 (95% CI; patients with known age). The pre-specified band for the same field of view was 0.90 to 1.10.

| Camera, image size (pixels) | Images | With age | Mean age (years) | Mean Scale\_resolution | Disc ratio |
| --- | --- | --- | --- | --- | --- |
| Canon 2984 × 2304 | 755 | 744 | 60.1 | 25.40 | reference |
| Canon 2390 × 1880 | 570 | 541 | 55.9 | 21.23 | 0.957 (0.933, 0.981) |
| Canon 2420 × 1880 | 254 | 241 | 59.2 | 21.12 | 0.924 (0.896, 0.951) |
| Canon 951 × 874 | 63 | 63 | 22.2 | 7.72 | 0.872 (0.838, 0.906) |
| Canon 2672 × 2056 | 5 | 3 | 42.0 | 22.43 | 1.022 (0.729, 1.219) |
| Nikon 2672 × 2056 | 766 | 66 | 53.6 | 21.89 | 0.897 (0.852, 0.941) |
| Nikon 2984 × 2304 | 9 | 6 | 47.5 | 25.26 | 0.937 (0.812, 1.146) |
| Nikon 2390 × 1880 | 3 | 1 | 73.0 | 21.17 | too few |

**Table S8.** Uncorrected A/V-width coefficients (95% CI) by unit and sample. AU = AutoMorph units; grid = standardised-grid units. All = all originals; excl. = without the 63 images of 951 × 874 pixels; adj. = all originals, adjusted for image-size group; n.i. = not interpretable, because camera is almost collinear with the Nikon image-size group in that model. Complete cases with a valid width, 1,148 to 1,184 per model.

| Biomarker, covariate | AU, all | AU, excl. | AU, adj. | Grid, all | Grid, excl. | Grid, adj. |
| --- | --- | --- | --- | --- | --- | --- |
| Arteriolar, age per 10 y | +1.59 (0.72, 2.45) | −0.76 (−1.32, −0.21) | −0.93 (−1.35, −0.46) | −0.101 (−0.124, −0.077) | −0.043 (−0.062, −0.023) | −0.042 (−0.060, −0.022) |
| Arteriolar, diabetes | −6.98 (−9.88, −3.88) | +0.95 (−1.03, 2.98) | +0.82 (−0.61, 2.31) | +0.217 (0.134, 0.300) | +0.026 (−0.034, 0.088) | +0.022 (−0.036, 0.084) |
| Venular, age per 10 y | +1.27 (0.37, 2.20) | −0.08 (−0.71, 0.55) | −0.24 (−0.75, 0.30) | −0.037 (−0.058, −0.013) | −0.015 (−0.036, 0.009) | −0.012 (−0.034, 0.010) |
| Venular, diabetes | −3.49 (−6.92, 0.07) | +0.98 (−1.62, 3.60) | +0.84 (−1.24, 2.98) | +0.098 (0.010, 0.191) | +0.026 (−0.058, 0.115) | +0.025 (−0.059, 0.115) |
| Arteriolar, Nikon camera | +6.72 (1.93, 11.65) | +3.83 (−0.43, 8.01) | n.i. | +0.218 (0.031, 0.411) | +0.290 (0.114, 0.474) | n.i. |
| Venular, Nikon camera | +5.44 (−0.14, 11.54) | +3.88 (−1.41, 9.11) | n.i. | +0.286 (0.046, 0.536) | +0.311 (0.071, 0.567) | n.i. |

**Without the low-resolution subgroup.** 2,368 recoloured copies remained for the sensitivity model. On the λ grid, the arteriolar age CI excluded 0 from λ = 0.05 upward. Female sex was associated with wider venules in every scenario except full transfer. Colour correction accounted for 17% to 29% of the camera coefficient under hue correction and the empirically informed λ (arteriolar change −0.96, −1.54 to −0.33, under hue correction). In the RPS tertiles, the subgroup had hidden the arteriolar difference in the full sample (+1.16, −0.47 to 2.61); at λ = 0.20 the arteriolar difference was 2.20 AU (0.94 to 3.36); the venular difference at the empirically informed λ was −0.58; and vessel density was slightly higher in the highest-RPS third (+0.0015, 0.0003 to 0.0027) and changed little with correction.

**Hue and lightness transfer together (post hoc, added after external review).** The main analysis applied the hue sensitivity in full and scaled only the lightness sensitivity by λ. Because each coefficient is linear in both shares, the coefficient for any hue share λ\_H and lightness share λ\_L follows exactly from the logged uncorrected, hue-only and full-transfer estimates (Table S9; point estimates). Along λ\_L = 0, the change and its bootstrap CI scale exactly with λ\_H: without the low-resolution subgroup, the arteriolar age coefficient changed by +0.11 AU per decade (0.08 to 0.15) at λ\_H = 0.5 and +0.22 (0.15 to 0.29) at λ\_H = 1. CIs for other combinations need the bootstrap replicates, which were not stored. The hue transfer check (Section 3.2) found observed chromatic slopes at least as large as predicted, which is consistent with, but does not establish, full hue transfer.

**Table S9.** A/V-width coefficients (AU; point estimates) on a grid of hue share λ\_H and lightness share λ\_L (emp. = empirically informed). Age coefficients are per 10 years; RPS tertiles = highest-minus-lowest-third difference. All = all 2,425 originals; Excl. = without the 63 images of 951 × 874 pixels. The empirically informed λ\_L was 0.10 (arteriolar) and 0.24 (venular) in All, and 0.00 and 0.09 in Excl. With λ\_H = 1, the age rows reproduce the hue-only, empirically informed and full-transfer columns of Tables 4 and 5; λ\_H = 0 with λ\_L = 0 is the uncorrected coefficient.

| Coefficient | λ\_H | All, λ\_L = 0 | All, λ\_L emp. | All, λ\_L = 1 | Excl., λ\_L = 0 | Excl., λ\_L emp. | Excl., λ\_L = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Arteriolar, age | 0 | +1.59 | +1.48 | +0.55 | −0.76 | −0.76 | −1.67 |
| Arteriolar, age | 0.5 | +1.73 | +1.63 | +0.70 | −0.65 | −0.65 | −1.56 |
| Arteriolar, age | 1 | +1.88 | +1.78 | +0.85 | −0.54 | −0.54 | −1.45 |
| Venular, age | 0 | +1.27 | +0.96 | −0.01 | −0.08 | −0.18 | −1.24 |
| Venular, age | 0.5 | +1.36 | +1.05 | +0.08 | −0.01 | −0.11 | −1.17 |
| Venular, age | 1 | +1.44 | +1.13 | +0.16 | +0.07 | −0.03 | −1.09 |
| Arteriolar, RPS tertiles | 0 | +1.16 | +1.67 | +6.26 | +3.61 | +3.61 | +8.43 |
| Arteriolar, RPS tertiles | 0.5 | −0.05 | +0.47 | +5.05 | +2.42 | +2.42 | +7.25 |
| Arteriolar, RPS tertiles | 1 | −1.25 | −0.74 | +3.85 | +1.24 | +1.24 | +6.06 |
| Venular, RPS tertiles | 0 | −0.82 | +0.73 | +5.55 | +0.52 | +1.05 | +6.69 |
| Venular, RPS tertiles | 0.5 | −1.63 | −0.09 | +4.73 | −0.29 | +0.24 | +5.88 |
| Venular, RPS tertiles | 1 | −2.45 | −0.90 | +3.92 | −1.10 | −0.58 | +5.07 |

## S4.3. Manual-Tracing Comparison (C)

Mean width (secondary): bias −15.28 AU (−16.05 to −14.56), limits of agreement −36.46 to 5.89, r = 0.61; per SD within FIVES, adjusted for category, the error changed by −1.82 AU with RPS (−2.91 to −0.85) and +2.22 AU with L\* (1.32 to 3.16). Without rejected images (n = 637), these were +0.27 (−0.59 to 1.07) and +0.85 (0.12 to 1.60), and the association with h was +1.90 (1.17 to 2.60). These outputs are in results/pc10\_v1 and results/pc10b\_v1. Four glaucoma images had zero or undefined Dice: two AutoMorph segmentation failures, and two very dark images whose aligned manual mask was empty. The correlation between AutoMorph and manual values was r = 0.950 for VD and r = 0.929 for FD. Per SD of RPS, adjusted for category, segmentation sensitivity changed by −0.042 (−0.057 to −0.028). Per SD of h, adjusted for category, VD error changed by +0.00045 (−0.00008 to 0.00100) and FD error by −0.0042 (−0.0097 to 0.0007) in all images; without rejected images, the VD-error association with h was +0.00099 (0.00043 to 0.00152) and the FD-error association −0.0003 (−0.0027 to 0.0020). The pre-registered Spearman correlations (unadjusted) with RPS were −0.21 for VD error, −0.14 for FD error and −0.23 for Dice, with L\* +0.26, +0.14 and +0.24, and with h +0.07, +0.04 and −0.01. Per SD of L\*, the category-adjusted odds ratio of rejection was 0.315 (0.187 to 0.467). Among normal eyes, 0 of 36, 1 of 76 and 15 of 88 images were rejected in the low, middle and high RPS tertiles. Direct standardisation of rejection gave 0.106 (0.051 to 0.179), 0.096 (0.062 to 0.132) and 0.313 (0.262 to 0.366) in the low, middle and high RPS tertiles; the model-based and direct estimates differ most in the highest tertile, where the AMD subgroup had only nine images and no rejects, and the model assumes the same tertile effect in every category. Scale\_resolution barely varied in FIVES (coefficient of variation 1.8%) and was not related to RPS (Spearman −0.03) or L\* (0.00).

**Table S10.** Mean RPS and mean background L\* by disease category in FIVES (200 images per category).

| Category | Mean RPS | Mean background L\* |
| --- | --- | --- |
| AMD | 11.95 | 36.3 |
| DR | 16.22 | 28.8 |
| Normal | 24.83 | 23.8 |
| Glaucoma | 30.79 | 18.7 |
