# Paper 2 protocol: image resolution and AutoMorph vessel measurements

**Version 1, written 2026-12-24 11:27 PST.** Published before any Paper 2 image was created or processed. After this, changes are only appended as time-stamped amendments (Section 17).

**Working title:** Which corrections preserve AI-derived retinal vessel measurements and their clinical associations when image resolution varies?
**Author:** Samarth Mishra (Independent Researcher, Cupertino, California, USA)

## 0. What has and has not been seen

Seen, from Paper 1 (under review, J Imaging Inform Med):
- AutoMorph outputs for 2,425 BRSET originals, called the *Paper 1 set* here, and the 145-image repeatability set.
- A post hoc result: 63 low-resolution Canon images (951 x 874 px, mean age 22.2) mainly drove the age and diabetes coefficients of both artery/vein (A/V) widths. For arteriolar width, as % of mean width per decade of age:

| Unit | All images | Without the 63 | Adjusted for image-size group |
|---|---|---|---|
| Default AutoMorph units (AU) | +1.5 | -0.7 | -0.9 |
| Standardised grid | -2.2 | -1.0 | -0.9 |

- The diabetes coefficient of arteriolar width followed the same pattern: -6.98 AU with all images and +0.82 AU after adjustment (interval including 0); +0.217 grid pixels with all images and +0.022 after adjustment (interval including 0).
- So removing the image-size factor (grid units) did **not** remove the distortion. It reversed its direction. H3b below is written with this known.
- Relative optic disc diameter of the 951 x 874 group: 0.872 (0.838 to 0.906) of the Canon 2984 x 2304 group.
- The AutoMorph code at commit 9a953e5 (Section 2).

**Feasibility counts** (notebook `pd00`, run 2026-12-24 from BRSET metadata and image headers only; AutoMorph was not run):

| Count | Images | Patients |
|---|---|---|
| Held-out set, before AutoMorph quality rejection | 2,971 | 2,597 |
| Held-out complete cases | 1,528 | 1,323 |
| of which 951 x 874 | 85 | 76 |
| R6 candidates (Canon 2984 x 2304, complete), Paper 1 set | 586 | 543 |
| R6 candidates, held-out set | 725 | 619 |
| R6 candidates, together | 1,311 | 1,162 |
| Paper 1 images of patients who cannot enter R6 (used first for R1) | 169 | 156 |

- The R3 minimum of 30 low-resolution patients is met (76). About 131 R1 images must still come from R6 candidates, which leaves about 1,031 R6 patients or slightly more.
- Mean age of held-out complete cases: 22.8 years (SD 8.5) in the 951 x 874 group and 59.3 to 61.4 in the three larger Canon groups. Of the other 1,417 Canon images, 194 fall in the 5th to 95th age percentile range of the low-resolution group (14 to 42 years), so age overlap is limited.
- In R6 a 25-year age gap can be reached at every share (largest gap 37.7 years at 10%).
- The Nikon camera contributes almost no complete cases (26 held-out images), because age is missing. The R3 associations therefore describe Canon images.

Not seen: any AutoMorph output on a downsampled image; any disc-calibrated association; any AutoMorph output on the held-out BRSET images (Section 3); any Fundus-AVSeg image or AutoMorph output (the dataset has not been downloaded). Image embeddings, but no vessel measurements, were computed for the held-out images in an earlier project.

## 1. Question

**Main question.** When image resolution varies systematically across a population, which corrections preserve AutoMorph's vessel measurements and their association with age: a disc-normalised pixel size, division by image size, statistical adjustment for image size, or a common resolution?

**Supporting questions.** How much of the error comes from the width scale and how much from segmentation (R1)? Does the distortion seen in Paper 1 appear in unseen images (R3)? How often do published AutoMorph studies leave the problem unaddressed (R7)?

**Roles.** R6 is the primary experiment. R3 is a secondary confirmatory experiment. R1, R2 and R5 establish the mechanism. R7 describes current practice. R4 goes to the supplement.

AutoMorph's documentation already asks users to supply the pixel size of each image. The default is therefore a documented default, not a software defect. This study concerns what happens, and what can be done, when that information is unavailable.

## 2. Facts from the code that shape the design

1. Reported width = width on a 912 x 912 grid x `Scale_resolution`, where `Scale_resolution` = pixel size (mm) x 1000 x crop diameter (px) / 912.
2. With the default pixel size (0.008 mm for every image), halving the pixels halves the reported width even if segmentation is identical. **This is arithmetic, not a finding.** It is reported as a verification.
3. The pixel size never reaches the networks. It changes only reported widths, CRAE/CRVE and disc/cup sizes, so no segmentation has to be rerun for calibration.
4. Every image is resized before segmentation: binary vessels 912 x 912, A/V 720 x 720, optic disc 512 x 512. Extra pixels above those sizes are discarded. Downsampling can therefore remove information only when the crop falls near or below the network input.

| Scale | Crop diameter (px, group mean) | / 912 (vessel) | / 720 (A/V) |
|---|---|---|---|
| 100% | 2,896 | 3.18 | 4.02 |
| 75% | 2,172 | 2.38 | 3.02 |
| 50% | 1,448 | 1.59 | 2.01 |
| 880 px (30.4%) | 880 | 0.96 | 1.22 |
| 25% | 724 | 0.79 | 1.01 |
| 18% | 521 | 0.57 | 0.72 |

The real 951 x 874 group has a crop diameter of about 880 px. The 18% condition (521 px) represents older, smaller images; the DRIVE dataset has a field of view of about 540 px. Two named small sizes are used throughout: **S880** (scale = 880 divided by the median crop diameter of the reference group, frozen in step 3 of Section 13) and **S18** (scale 0.18).

## 3. Data

- **BRSET v1.0.1**, PhysioNet, credentialed access. Per-image values never leave Kaggle; only aggregates are published.
- **R1 sample:** from the 755 Canon 2984 x 2304 images of the Paper 1 set, keep those with all five primary biomarkers non-missing, in the fixed superset order. Images of patients who cannot enter R6 (no Canon 2984 x 2304 image with complete covariates) are drawn first, because R1 needs no covariates; if there are fewer than 300, the rest is drawn from the other patients. Both draws use `random_state=2027`. This keeps as many patients as possible for R6.
- **Held-out set (R2, R3 confirmatory):** rows 2,501 to 6,000 of the fixed superset order (`adequate.sample(n=6000, random_state=2026)`), after removing every patient who has an image in rows 1 to 2,500. AutoMorph has never been run on these images.
- **R6 set:** Canon 2984 x 2304 images with complete covariates, from the Paper 1 set and the held-out set together. The outcome of R6 is the error of a correction on the same photographs, not an association in new patients, so images whose full-resolution output has been seen can be used. No downsampled output of any of them has been seen. **Every patient with an image in the R1 sample is excluded from R6**, because the R1 sample supplies the factor for correction (b). R6 is therefore not described as unseen validation: images with a previously analysed full-resolution output (Paper 1 set) and newly processed images (held-out set) are counted separately in every R6 table, and R6 is repeated in the held-out images alone.
- **Exclusion, as in Paper 1:** an image is excluded if its original is graded "reject" by AutoMorph (M1 = 2). A reduced copy is **never** excluded because of its own grade, since that would hide failures caused by downsampling.
- **Feasibility counts before this protocol is frozen:** notebook `pd00` counts images, patients, complete cases and age overlap by group from BRSET metadata and image headers only. AutoMorph is not run. The counts are in Section 0.
- **Fundus-AVSeg** (secondary, R5): all 100 images from 100 patients, Zeiss Visucam 200 or Canon, 2656 x 1992 or 1280 x 1280 px, with arteries and veins traced by hand by ophthalmologists (doi 10.1038/s41597-025-05381-2; data doi 10.6084/m9.figshare.27938034; CC BY-NC-ND 4.0). It was published after the AutoMorph weights. Images and altered copies are not redistributed; only group results are published.

## 4. Measurements

- AutoMorph commit 9a953e5, published weights, no training, macula-centred outputs. The M1 grade is recorded (exclusion rule in Section 3).
- **Primary biomarkers (5):** vessel density (VD), fractal dimension (FD), mean width; arteriolar width, venular width.
- **Secondary:** CRAE and CRVE (Knudtson, zone B), A/V fractal dimension, A/V tortuosity, relative optic disc diameter, M1 grade, share of missing values. Hubbard CRAE/CRVE are not used: their formulas contain fixed constants, so they cannot be rescaled between units.
- **Width units:**
  - *Default AU:* 0.008 mm per pixel for every image.
  - *Standardised grid:* AU divided by `Scale_resolution`. This equals image-size-only calibration up to a constant.
  - *Calibrated AU:* default AU x (calibrated pixel size / 0.008).
- **Calibrated pixel size, called relative optic-disc normalisation in the paper, by camera x image-size group g:** 0.008 x median disc diameter in the reference group / median disc diameter in group g. Disc diameter is in original pixels (equivalent diameter of the AutoMorph disc mask on the grid x crop diameter / 912). Reference: Canon 2984 x 2304. Factors are estimated **only in the Paper 1 set** and then frozen. Groups with fewer than 30 images there use image-size-only calibration.
- The reference group's true pixel size is unknown, so calibrated AU are relative, not physical, units. If average disc size or field of view truly differs between groups, this step can remove a real difference or add an artificial one. It is compared with division by image size without assuming that either is correct. This is stated wherever they appear.
- **Implausible values:** outside median +/- 5 x 1.4826 x MAD of the Paper 1 set, applied to widths in **grid units**. (Applied in AU, the rule could delete low-resolution images because of the scale under study.) Results without this rule are reported as a sensitivity analysis.

## 5. R1: controlled downsampling, anatomy fixed

- **Conditions (5 per image, 1,500 inputs):** 100% control, 50%, S880, 25%, S18. Pillow LANCZOS on the sRGB image, new size = round(scale x width), round(scale x height), then JPEG quality 95, 4:4:4. The control has the same JPEG step.
- **Outcome:** change from control. Widths are compared in grid units. Default and calibrated AU are also reported, using the true pixel-count ratio as the calibration.
- **Decomposition:** log(AU ratio) = log(`Scale_resolution` ratio) + log(grid-width ratio). The first term is the scale effect, known by construction; the second is the segmentation effect, which is what R1 tests.
- **Agreement statistics:** ICC(2,1) (two-way random effects, absolute agreement, single measurement) and Bland-Altman mean difference with 95% limits of agreement, control against each reduced size, for every primary biomarker, as is usual in retinal vessel measurement studies.
- **Margins:** m_rep = SD of (perturbed minus original) / sqrt(2) in the Paper 1 repeatability set. VD 0.001492; FD 0.00403. Width margins are recomputed in grid units with the same formula before any downsampled output is read.
- **Classification (as in Paper 1):** *robust* if the 95% CI lies within +/- m_rep; *sensitive* if the CI excludes 0 (Holm across the 5 primary biomarkers) and |mean change| > m_rep; otherwise *inconclusive*.

**H1 (width measurement at realistic resolution).** At 50% and at S880, all three widths in grid units are robust.
**H2 (segmentation loss).** At S18, VD and FD are sensitive, with a decrease. The dose-response over all scales and the 25% condition are secondary.
**Check on the calibration itself.** Relative disc diameter should not change with downsampling. If it changes by more than 5% at S880 or S18, disc-based calibration is itself resolution-dependent, and this is reported next to every calibrated result.

## 6. R2: calibration of the BRSET images

Frozen group factors are applied to the Paper 1 set and to the held-out set. By Section 2, item 3, this is a multiplication. It is verified by running the real pipeline with a resolution file on 20 images; the maximum relative difference must be below 1e-6.

## 7. R3: the association in unseen images (secondary confirmatory)

- **Model (as in Paper 1):** linear regression of each A/V width on age (per 10 years), female sex, diabetes, any diabetic retinopathy, hypertension and camera; complete cases. Coefficients are expressed as % of the mean width in the same unit, so units can be compared.
- **Confirmatory data: held-out set.** The Paper 1 set is reported beside it, labelled as previously seen.
- **Image-size-adjusted benchmark:** the same model in grid units plus camera x image-size group (which replaces the camera term).

**H3a.** Age coefficient of arteriolar width, all held-out images: default AU minus calibrated AU. Supported if the 95% CI excludes 0 and the difference is positive. Because default widths scale with pixel count, support is likely whenever the low-resolution patients are much younger. H3a therefore confirms the size of the effect in unseen data and is not presented as a surprising result.
**H3b (does calibration agree with size adjustment?).** Calibrated coefficient minus benchmark coefficient. *Agrees* if the 95% CI lies within +/- 0.5 percentage points per decade; *disagrees* if the CI lies wholly outside that range; otherwise *inconclusive*. **Prediction from Paper 1: they disagree,** because grid units differed from the benchmark by about 1.3 points. The benchmark is not the truth: the low-resolution group is also the youngest, so size adjustment may remove some real age effect. R6 tests every correction against a full-resolution reference.
- **Secondary:** venular width; diabetes, sex and camera coefficients; all models without the 951 x 874 group; per-image disc calibration; calibrated pixel sizes shifted by +/- 10%, the uncertainty that the published disc-based method reports.
- **Attribution (secondary):** the S880 grid-width change from R1 is subtracted from the 951 x 874 images and the coefficients recomputed. This estimates how much of any remaining distortion is segmentation and how much is something else (field of view, magnification, or a real difference in young people).
- **Missing data:** complete cases, as in Paper 1. Images, patients, image-size groups, age and sex are compared between complete and incomplete cases, because age is missing for most Nikon images.
- **Too few low-resolution images:** group sizes are counted from image headers before segmentation. If fewer than 30 **patients** with a 951 x 874 image are complete cases, H3a and H3b are reported as inconclusive whatever their CIs.

## 8. R4 (supplement): does a correction avoid creating a false association?

The true association is zero by construction. Patients in the R6 set are split at random into two equal groups. Reduced copies (S880, then S18) replace the originals of 0, 5, 10, 25 or 50% of patients in one group and none in the other. 2,000 repetitions. Reported for default AU and each correction in Section 10: the false difference in arteriolar width (% of mean) and the false-positive rate at 5%. This uses outputs already made for R6.

## 9. R5 (secondary): agreement with manual artery and vein tracing

The full-resolution reference in R6 is AutoMorph's own estimate. R5 asks how AutoMorph agrees with human tracing as resolution falls.

- **Inputs:** 100 Fundus-AVSeg images at three sizes (original, crop reduced to 880 px, crop reduced to 521 px; same resampler and JPEG step as R1), 300 inputs.
- **Reference measurement:** AutoMorph's own feature code applied to the manual artery and vein masks, resampled to the 912 grid with nearest neighbour. Crossing pixels count for both vessel types; pixels marked uncertain count for neither, and their share is reported. These are annotation-derived widths, not physical diameters.
- **Outcomes:** arteriolar and venular width in grid units, VD and FD: ICC(2,1), Bland-Altman mean difference and 95% limits of agreement at each size, and the change in mean difference from the original size (95% CI, image bootstrap, one image per patient). Dice for arteries and veins. Results by image size and by the dataset's quality label are descriptive.
- **Use:** shows whether lower resolution moves AutoMorph away from human tracing. With 100 images it is an estimate, not a hypothesis test. The dataset paper reports no ages that we could find, so no association is tested.

## 10. R6 (primary experiment): which corrections work

**Why this design.** In real data the true age association is unknown, so corrections cannot be ranked there. Here the same photographs exist at full and reduced resolution. The full-resolution result is the **full-resolution reference**. It is not anatomical truth: it is AutoMorph's own estimate, and R6 measures only the error added by lower resolution.

- **Images:** the R6 set (Section 3). Each image has its original and two reduced copies, S880 and S18, made exactly as in R1.
- **Reference:** age coefficient of arteriolar width with every image at full resolution, in % of mean width per decade, from the R3 model without the camera term (one camera model).
- **Mixtures:** at one small size at a time, the reduced copy replaces the original in 5, 10 or 25% of images, chosen at random or with a preference for younger patients. All images of a patient are replaced together. Target mean age gap 0, 15 or 25 years; if a gap cannot be reached, the largest reachable gap is used and reported.
- **Compared:** (a) no correction, default AU; and four corrections: (b) relative optic-disc normalisation; (c) division by image size (grid units); (d) grid units adjusted for image-size group; (e) common resolution, where every image uses its reduced copy.
- **Factor for (b):** median disc diameter of the originals divided by that of the reduced copies, each in its own pixels, estimated in the **R1 sample** at the same small size and frozen before R6 is analysed. The factor of the real 951 x 874 group is not used, because it also contains that group's different field of view or magnification.
- **Outcome:** bias = coefficient after correction minus reference, on the same patients, averaged over random mixtures. Each of 2,000 bootstrap replicates resamples patients and averages 10 new mixtures. All images of a resampled patient stay together, so dependence within patients is kept. Averaging removes only the randomness of the mixtures; it adds no independent patients. The number of patients is reported beside every interval, and the spread of single mixtures is reported separately, because a real study has only one.

**H4 (primary).** In the main setting (10% reduced copies, 25-year or largest reachable gap), each of the four corrections is classified, at S880 and at S18:
- *works:* the CI of the bias lies within +/- 0.5 percentage points per decade;
- *fails:* the CI lies wholly outside that range;
- *inconclusive:* otherwise. An inconclusive correction is not described as working.

CIs are 98.75% (Bonferroni over the four corrections within a small size). S880 represents BRSET; S18 is the demanding case.

**Predictions, stated now.** At S880 all four corrections work, because little detail is lost below the network input. At S18 segmentation deteriorates; (b) and (c) only rescale and cannot repair that, so they fail if grid widths shift by more than about 5%. (d) absorbs an average shift, and (e) makes the shift common to everyone, so they should have less bias but wider intervals.

- **Direct comparisons (secondary):** difference in absolute bias between each pair of corrections in the main setting, 95% CI, Holm over the six pairs.
- **Sensitivity to the margin:** classifications repeated at +/- 0.25 and +/- 1.0. The +/- 0.5 margin decides. It is an operational research threshold, about half the size-adjusted coefficient in Paper 1, not a clinical one.
- **Other settings (secondary):** all shares and gaps, venular and mean width, held-out images only. For VD and FD, which have no unit, (a), (d) and (e) are compared.
- **Source of the error (secondary):** for each mixture, the bias in default AU is split into the part obtained by changing only `Scale_resolution` while keeping the full-resolution width in grid units (scale error, segmentation fixed) and the remainder (segmentation error). R1 gives the same split for each image.
- **Association recovery (secondary):** the signed and absolute error of the coefficient with 95% CIs, and whether the corrected coefficient has the same sign as the reference and a CI that excludes 0 when the reference does. Percentage recovery is not used, because it is unstable when the reference is near 0. A correction is never judged by whether the age coefficient becomes statistically significant.
- **Recovery of measurements (secondary):** for each corrected reduced copy against its own original: ICC(2,1), Bland-Altman mean difference and 95% limits of agreement, with proportional bias checked, and mean % difference.
- **Standard calibre summaries (secondary, descriptive):** CRAE, CRVE and their ratio (AVR), Knudtson formulas, zone B. AVR has no unit, so the width scale cancels; it is reported without correction to show whether a scale-free measure avoids the problem. These summaries are missing in most macula-centred images (available in about 65 of 300 in Paper 1), so the number available is always reported and no claim rests on them.
- **Quality rejection and failure (secondary, reported for every reduced size in R1 and R6):** (i) share of copies graded reject although the original passed, with a patient-clustered 95% CI; (ii) share with a missing or implausible width; (iii) age, sex, diabetes and diabetic retinopathy of patients whose copies are rejected compared with the others, descriptively; (iv) the main-setting classification repeated only in images that pass at both resolutions. The primary analysis uses every image with a usable width at both resolutions, whatever the grade of the copy. If (iv) changes a classification, both results are given in the abstract.
- **Recommendation:** the correction that works at both small sizes in the main setting; ties are broken by the number of other settings in which it works, then by the narrower CI. If none works at S18, the recommendation is limited to S880 and the paper says so.
- **What R6 cannot show:** the copies have the anatomy, camera and field of view of their originals. A failure of (b) caused by real differences in disc size or field of view can appear only in R3.
- **Real data:** correction (e) is also run on the whole held-out set (groups with a crop above 880 px reduced to it, all images given the same JPEG step), so R3 reports all of them.

**Design calculation (invented data, no BRSET values, 2026-12-24).** Patients with an age SD of 14 years and 12% width noise, 10% reduced copies, 25-year gap. With 700 patients and one mixture per replicate, the 98.75% half-widths for (d) were 0.56 to 0.59, so even an unbiased correction would have been inconclusive. With 1,200 patients and 10 mixtures they were 0.30 to 0.33 for (d) and 0.26 to 0.72 for (e). Repeated at the counted size (1,000 patients, age SD 16.5 years, 10 mixtures): 0.16 to 0.21 for (d) and 0.24 to 0.68 for (e). A 5% shift in grid width gave a bias of about 0.6 for (c). This is why the R6 set is pooled, mixtures are averaged and the main share is 10%. Correction (e) may still be inconclusive at S18 if segmentation becomes very noisy.

## 11. R7: how published AutoMorph studies handle resolution

A methodological survey, not a systematic review of effects. No study is read for data extraction before this protocol is pushed.

- **Source list:** papers citing the AutoMorph paper (Zhou et al 2022) in OpenAlex, plus the PubMed search `AutoMorph AND (retinal OR fundus)`, both exported on one logged date. On 2026-12-23 these gave 222 and 18 records.
- **Include:** original studies, including preprints, in English, that ran AutoMorph on colour fundus photographs and report a result for vessel width, CRAE or CRVE. **Exclude:** reviews, papers that only cite AutoMorph, studies using only its segmentation or quality grader, the author's own papers, and papers whose full text cannot be reached lawfully (counted).
- **Size:** all eligible studies; if more than 60, a random 60 (seed 2027).
- **Items:** unit reported; pixel size or resolution file reported; image size reported; number of cameras and of image sizes; any correction (calibration, adjustment, common resolution, single device); whether a width association is interpreted in the abstract.
- **Main outcome:** proportion of studies with more than one image size, or image size not reported, **and** no stated correction. Wilson 95% CI. "Not reported" is counted separately from "reported and not corrected", because missing reporting does not show an error.
- **Reading:** extraction with AI assistance using a fixed form with a supporting quotation for each item; the author checks every item against the paper. A blinded second extraction of 20% is compared (kappa).
- Results are reported in total, without claiming that any named study is wrong.

## 12. Statistics

Patient-clustered bootstrap, 2,000 resamples, seed 11, same resamples across conditions and units (R5: image-level, one image per patient). Holm correction across the 5 primary biomarkers within each R1 condition. H4 is the primary hypothesis, with Bonferroni-adjusted CIs over the four corrections within each small size. The two sizes answer separate questions and are not pooled. H1, H2, H3a and H3b are secondary confirmatory tests, each reported whatever its result. Two-sided 95% CIs unless stated. Software versions are logged.

**Agreement statistics (R1, R5, R6).** ICC(2,1) is the absolute-agreement form, not the consistency form. ICC, mean difference and both limits of agreement are given with 95% CIs, separately for each biomarker, each reduced size and each correction; sizes and corrections are never pooled. Some patients contribute more than one image, so the limits of agreement use the method of Bland and Altman (2007) for several observations per person, in which the variance of the differences is the sum of the between-patient and within-patient parts. All CIs come from the patient-clustered bootstrap. Sensitivity analysis: one randomly chosen image per patient (seed 2027). R5 has one image per patient. Agreement statistics support the association analysis in R6 and do not decide H4.

**Scope of conclusions.** Conclusions are limited to AutoMorph at this commit, and the abstract says so. A second pipeline is not part of this protocol. If one is run later, it is added as a time-stamped amendment and labelled exploratory.

**Reporting guidelines.** GRRAS for measurement agreement (R1, R5, R6), CLAIM 2024 for the AI pipeline and STROBE for the associations (R3). Completed GRRAS, CLAIM and STROBE checklists are submitted with the paper, with items that do not apply marked as such. R7 is described as informed by the PRISMA-ScR items on search, selection and data charting; it is not a scoping review and full PRISMA-ScR compliance is not claimed.

## 13. Order of work and stopping rules

0. Feasibility counts (pd00, metadata only; done). 1. Publish this protocol. 2. Mock tests on synthetic images with known answers. 3. Freeze and log width margins and calibration factors. 4. R1. 5. Held-out segmentation. 6. Reduced copies of the held-out and R6 sets. 7. R3, R4, R6. 8. R5. R7 needs no images and can run at any time after step 1.
- Technical check on the first 20 R1 images (all conditions): features for at least 80% of copies at S880, and time per input within 1.5 x 9.5 s. The check cannot stop the study because of a result.
- If AutoMorph fails on more than 20% of copies at a scale, that scale is reported as a failure rate and its feature changes as descriptive.
- No interim look at R3 or R6. No condition, image or model is added because of a result.
- AutoMorph can assign pixel sizes to the wrong images if one file is unreadable (code check, item 7). Calibration is therefore applied after the run, by image name, and the number of rows is checked.

## 14. Compute (from logged Kaggle timings: 8.7 to 9.5 s per input on T4 x 2; M3 5.3 to 7.9 s per input on 4 CPUs)

| Part | Inputs | GPU session hours | CPU hours |
|---|---|---|---|
| R1 | 1,500 | 3.6 to 4.0 | 2.2 to 3.3 |
| Held-out set, originals | 2,971 | 7.2 to 7.8 | 4.4 to 6.5, in shards |
| Held-out set, common resolution (also gives its S880 copies for R6) | at most 2,971 | 7.2 to 7.8 | 4.4 to 6.5, in shards |
| Other R6 copies: S18 held-out (725), S880 and S18 of the Paper 1 images (455 x 2) | about 1,635 | 4.0 to 4.3 | 2.4 to 3.6 |
| R5 | 300 | 0.7 to 0.8 | 0.4 to 0.7 |
| R7 | none | 0 | 0 |
| Total | about 9,380 | 22.7 to 24.7 | 13.8 to 20.6 |

## 15. Limitations stated in advance

Downsampling removes pixels but does not reproduce a different sensor, lens or compression. One country, two cameras and one low-resolution group, whose patients are also much younger, so resolution, age and possibly field of view are entangled in the real data; only R1 separates them. BRSET has no axial length or refraction, so eye-related magnification (Yii 2025) cannot be corrected and may differ between young and older patients. Disc-based calibration assumes the same average disc size in every group. Results apply to AutoMorph at this commit. Fundus-AVSeg adds a second dataset for measurement agreement only; all associations come from BRSET. Held-out images come from the same dataset, so this is not external validation. The R1 sample favours patients with incomplete covariates, who may differ slightly from the others. R6 plants a resolution difference only, so a correction that works there may still fail in real data. R7 covers one tool and depends on what authors report.

## 16. Relation to Paper 1

Paper 1 reported the 63-image effect and the unit reversal post hoc, in one sample. Paper 1 asked whether fundus colour biases measurements. Paper 2 asks which corrections recover measurements and associations when resolution varies. New here: the comparison of corrections against a full-resolution reference (R6), controlled downsampling (R1), relative optic-disc normalisation (R2), a test in unseen images (R3), the null-association test (R4), manual tracing across scales (R5) and the survey (R7). The shared images and the post hoc finding are disclosed in the paper and the cover letter. Paper 1 is cited and not reused.

**Limits on novelty, from the literature check.** Resolution effects on vessel width (Pauli 2012, Cunnac 2026) and correction of eye-related magnification, including three formulas compared on one association (Yii 2025), are already published. Li 2026 (medRxiv, doi 10.64898/2026.03.03.26347501; read as a summary only) used AutoMorph masks from 2,309 visits to study scaling error from axial length and its correction; by that summary it did not vary image resolution or test associations. It must be read in full before the Introduction is written. The claim here is limited to differences in **image resolution between photographs** in a fully automated pipeline.

## 17. Amendments

**Amendment 1, 2026-12-26.** The commit that adds this section gives the time of posting.

**Part A. The survey (R7).** R7, the survey of published studies (Section 11), will not be reported in the resolution paper. It will be reported separately.

- **When this was decided:** after experiments R1 to R6 were completed and after preliminary findings of R7 had been examined.
- **Why:** the survey answers a different question from the experiments. It also needs a wider scope than one tool, and two people who read every paper.
- **What was known:** the survey was incomplete. Of the records read so far, 27 were judged eligible and 8 met the definition of the main outcome. These counts are preliminary: 15 full texts had not been reached, three records were unresolved, five records had not been checked by the author, and the second reader had not started. No proportion or confidence interval had been calculated.
- **What does not change:** R1 to R6, their hypotheses, margins, outcomes and analyses. Section 11 is kept as first published.
- **What the resolution paper will say:** that a survey was planned in this protocol, that it was moved to a separate report, when this was decided, and that preliminary findings were known.
- **What follows:** the separate survey will have its own protocol, published before any further literature search, screening or data extraction. It will not be fully prospective. Its protocol will describe the work already done and the preliminary findings known when it was written. All existing survey records will be kept.

**Part B. Secondary measurements that were not analyzed.** Section 4 lists the fractal dimension and tortuosity of arteries and veins separately as secondary measurements. They were left out of the analysis code of R1, R5 and R6. This was noticed on 2026-12-26, when the results were compared with this protocol. No result for them in reduced copies has been seen. No hypothesis, margin or primary outcome depends on them. The resolution paper says that they were not analyzed.
