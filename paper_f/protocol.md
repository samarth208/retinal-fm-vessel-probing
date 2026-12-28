# Does a retinal image classifier tell which eye has diabetic retinopathy? Protocol for a within-person analysis in BRSET and mBRSET

**Version 1, 2026-12-27. Posted before any model was trained or any photograph was scored. The posting time is the time of the commit that adds this file.**

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360. Contact: samarthmishra208@gmail.com.

## 1. Background

Classifiers that grade diabetic retinopathy from fundus photographs are usually judged by comparing eyes with disease against eyes of people without disease. That comparison mixes two abilities: seeing disease in this eye, and seeing that this is the kind of person who has disease. Two eyes of one person share age, diabetes history, camera and pigmentation. A clinician who reads the result for one eye needs the first ability.

People with retinopathy in only one eye allow the two to be separated, because the same diseased eye can be compared with the person's own unaffected eye, with unaffected eyes of other affected people, and with eyes of people without retinopathy. The statistics exist. For data with several regions of interest per case, Du et al defined a within-cases AUC (separating regions with and without disease inside each case) and a between-cases AUC, and gave variance estimators for the latter (Stat Methods Med Res 2022;31(11):2069-2086, doi 10.1177/09622802221111539). Brentnall et al proposed a matched concordance index for matched case-control studies: the average, over matched groups, of the share of controls whose marker is below the case's, with ties counted as half, and bootstrap intervals that resample whole groups (Stat Med 2015;34(3):396-405, doi 10.1002/sim.6335). C1 below is this index with the person as the matched group. This study applies these ideas to the two eyes of one person; it does not propose a new statistic. Several studies use both eyes. Qian et al combined both eyes to improve retinopathy grading ("Two Eyes Are Better Than One", IEEE EMBC 2021, doi 10.1109/embc46164.2021.9630812). Ullah et al (arXiv 2611.39106) supervised each eye separately and audited leakage between fellow eyes in ODIR-5K. A 2026 preprint (arXiv 2611.38022) removed age and sex directions from frozen foundation-model features, keeping both eyes of a patient in one fold, but did not compare fellow eyes. Li et al (medRxiv 2026, doi 10.64898/2026.10.23.26366103) compared image-level and patient-level benefit of model updates in BRSET, mBRSET and DeepDRiD. Rashidisabet et al (Transl Vis Sci Technol 2026;15(7):3, doi 10.1167/tvst.15.7.3) modelled diabetes without retinopathy as its own stage and found it separable from no diabetes, which bears on the control group here. In searches on 2026-12-25 to 2026-12-28 (FastTrack duplication test with 30 and 40 nearest papers, and web searches), no study was found that compares within-person and between-person discrimination of a fundus classifier. This does not prove that none exists. The search was repeated on 2026-12-27 with the final question.

## 2. Question

For eyes with diabetic retinopathy in people whose other eye has none, how does the classifier's ability to rank the diseased eye above the person's own unaffected eye compare with its ability to rank it above eyes of people with diabetes and no retinopathy, the comparison that usual evaluations make?

Two things can make these differ, in opposite directions. A person's two eyes share camera, age and pigmentation, so they tend to score alike; this makes the person's own unaffected eye easier to rank below the diseased eye. A shift shared by both eyes of people with retinopathy (recognition of the person, early disease that was not graded, or other differences between the groups) makes eyes of people without retinopathy easier to rank below the diseased eye. In simulation (pf01 and pf02, Section 7), how alike the two eyes score changed only the comparison between the person's own eye and other affected people's unaffected eyes, and a shift shared by both eyes of affected people changed only the comparison between other affected people and people without retinopathy. The question is therefore two-sided, and the parts are reported separately because they can cancel out.

## 3. What was already known when this protocol was written

This protocol is not fully blind to the data. Before it was written, the author counted people in the label files (notebook pf00, Kaggle, label files only; log: Paper_F_Experiment_Log.md, 2026-12-27). No image was opened, no feature was extracted or read, and no model was run. The counts that shaped the design were:

- Clear pairs of adequate quality (retinopathy in exactly one eye, both eyes graded, no disagreement among the images of one eye): **83 in BRSET and 75 in mBRSET**. With all graded images, BRSET has 105.
- BRSET, adequate quality: worse eye mild 23, moderate 43, severe or proliferative 17. mBRSET: 137 people have retinopathy in exactly one eye, but 62 of them are not clear pairs because images of one eye disagree; of the 137, the worse eye is mild in 71.
- People with diabetes and no retinopathy in either eye, adequate quality: 745 in BRSET, 845 in mBRSET.

Before posting, a count-only check of the feature files was also run (notebook pf00b; log 2026-12-27). It opened the feature files only to count rows and check for empty rows. It found that existing RETFound and DINOv2 features cover all 14,280 adequate-quality BRSET photographs, that existing DINOv2 features cover all 4,859 adequate-quality mBRSET photographs, and that the file labelled as mBRSET RETFound features from the author's earlier work in fact holds BRSET photographs. RETFound features for mBRSET are therefore extracted after posting (Section 5).

The earlier plan required 150 clear pairs in one dataset for the main test. Neither dataset reaches it. **The decision to combine the two datasets in the main result was taken after these counts were known and before any score was seen.** The main outcome was then changed, still before any score was seen, after a simulation of the earlier main outcome (within-person minus between-person concordance; Draft 1, pf01) showed that it reflects only how alike a person's two eyes score. The author used the same datasets in two IEEE JBHI submissions and in two earlier papers (one under review at J Imaging Inform Med, one submitted to Biomed Phys Eng Express). Those works asked different questions.

## 4. Data

- **BRSET** (PhysioNet, version 1.0.1: the label file has the column names that version 1.0.2 of 2026-07-27 renamed): 16,266 photographs of 8,524 people, Canon and Nikon cameras, an ICDR grade and a quality label for each photograph.
- **mBRSET** (PhysioNet, version 1.0, the only version): 5,164 photographs of 1,291 people with diabetes, handheld camera, several photographs per eye, an ICDR grade and a quality label for each photograph.
- Both are used under the author's PhysioNet credentials and data use agreements, on private Kaggle datasets with internet off. No image, per-image value, image name or per-person value is placed in any online AI tool or posted publicly. Only aggregates are shared, with groups of 1 to 9 shown as <10.

**Eye labels in BRSET.** Version 1.0.2 of BRSET reviewed the eye column (exam_eye) for accurate mapping of left and right eyes. This study uses version 1.0.1. A person whose photographs are all recorded under one eye code cannot be a clear pair or a control and is left out; their number is reported. A left-right swap that keeps two different codes does not change any comparison, because grades are recorded per photograph.

**Definitions.** Retinopathy: ICDR grade 1 or higher. An eye's grade is the highest grade among its adequate-quality photographs. A clear pair is defined as in Section 3. **Control people:** people recorded as having diabetes, with both eyes graded and no retinopathy in either eye. Only adequate-quality photographs are used unless a sensitivity analysis says otherwise.

## 5. Model

- **Features:** frozen image features, no fine-tuning. Both sets use the same preprocessing: resize the shorter side to 256 pixels (bicubic), center-crop to 224 x 224, ImageNet normalization.
  - **RETFound (primary):** ViT-L/16 with the RETFound MAE color fundus photograph weights (RETFound_mae_natureCFP.pth), class token of the last layer, 1,024 values. BRSET: the existing features from the author's earlier work. mBRSET: extracted after posting with the same code (notebook pf03), before any classifier is fit. pf03 first re-encodes 64 BRSET photographs and stops unless every one has cosine similarity above 0.999 with the stored BRSET features.
  - **DINOv2 (check):** ViT-L/14 (dinov2_vitl14, official repository), class token, 1,024 values. Existing features for both datasets.
- **Coverage (pf00b, before posting):** BRSET RETFound and DINOv2, 14,280 of 14,280 adequate-quality photographs; mBRSET DINOv2, 4,859 of 4,859; mBRSET RETFound to be extracted. pf04 stops if any needed photograph has no feature row.
- **Classifier:** logistic regression with L2 penalty on standardized features, predicting retinopathy for each photograph. The penalty is chosen from {0.01, 0.1, 1, 10} by AUROC in an inner 5-fold cross-validation grouped by person, inside the training folds only.
- **Cross-validation:** 5 folds, grouped by person, so that both eyes of a person are always in the same fold. Folds are stratified by person type (clear pair; retinopathy in both eyes; control; other), random seed 2027, separately in each dataset. Each model is trained on all adequate-quality photographs of the people in the other four folds, whatever their eye grades. Training is not restricted to people whose two eyes agree.
- **Eye score:** the mean of the logit scores of the eye's adequate-quality photographs, from the model that did not see that person.
- No model is trained on both datasets together.

## 6. Outcomes

For each clear-pair person *i*, the same diseased eye is compared in three ways. All comparisons are within one dataset and **within one fold**, because models from different folds do not share a scale. Ties count 0.5.

1. **Own eye:** *c1_i* = 1 if the diseased eye scores above the same person's unaffected eye, 0 otherwise.
2. **Other affected people:** *c2_i* = the share of unaffected eyes of the other clear-pair people in the same fold that score below the diseased eye.
3. **Control people:** *c3_i* = the share of eyes of control people in the same fold (both eyes of each) that score below the diseased eye.

In each dataset, C1, C2 and C3 are the means over clear-pair people.

**Main outcome:** **C3 minus C1**, computed in each dataset and combined as the average of the two datasets' values, weighted by the number of clear pairs analysed in each (expected 83 and 75). A positive value means that the usual comparison (against people without retinopathy) overstates the ability to tell which of a person's eyes is diseased; a negative value means it understates it.

**Always reported with the main outcome**, in each dataset and combined:

- **C3 minus C2:** reflects recognition of the person, early disease that was not graded, or other differences between affected and control people. These data cannot separate the three.
- **C2 minus C1:** reflects how alike a person's two eyes score.
- C1, C2 and C3 themselves.

The two parts add up to the main outcome and can cancel out, so **a main result near zero does not mean there is no person signal**.

**Secondary outcomes**

- **Unaffected eye against control eyes, adjusted:** eye scores of the unaffected eyes of clear-pair people against eyes of control people, by linear regression of the eye score on group, age, sex, fold and, in BRSET, camera; both eyes of control people are used. Complete cases only, with numbers reported. mBRSET is reported first, because everyone there has diabetes.
- **Ordinary AUROC:** eye-level AUROC in each dataset, computed within each fold and averaged over folds. The main outcome and its parts by severity of the worse eye (mild; moderate or worse), in each dataset and combined.
- **A model that sees only the person:** logistic regression on age and sex, and in mBRSET also diabetes duration (dm_time) and insulin use (insulin), cross-validated as in Section 5. Its eye-level AUROC is reported as an illustration of how far person-level information alone goes. It gives both eyes of a person the same score, so its C1 is 0.5 by construction; this is not a finding.

**Not included:** training a model to rank the two eyes (option E of the plan).

## 7. Statistics

- **Confidence intervals:** percentile bootstrap, 2,000 resamples, resampling clear-pair people and control people with replacement **within each dataset**, keeping each person's fold and scores. The main outcome, its parts and the combined values are recomputed in every resample with the same weights. Models are not refit inside the bootstrap, so the intervals describe sampling of people, not variation in model training; sensitivity analysis S2 addresses the second.
- **Interpretation of the main result:** a 95% interval entirely above zero means that the usual comparison overstates the ability to tell which eye is diseased; entirely below zero, that it understates it. **An interval that includes zero is reported as inconclusive, not as "no difference"**, and the two parts are reported in every case.
- **Agreement between datasets:** the two datasets are said to disagree if their main-outcome values have opposite signs and at least one interval excludes zero, or if the bootstrap interval of the BRSET value minus the mBRSET value excludes zero. If they disagree, the paper says so plainly in the Abstract and the Results, and the combined result is described as an average over datasets that do not agree.
- **Expected precision, set before any score was seen:** Simulation pf02 (no data; pf02_precision_simulation.py and .csv). Assumptions: normal scores; a share rho of score variance shared by a person's two eyes (0, 0.3, 0.5 or 0.7); a shift g shared by both eyes of people with retinopathy (0, 0.25 or 0.5 score standard deviations); true C2 of 0.65, 0.75 or 0.85; 5 folds; 83 and 75 clear pairs; 745 and 845 control people with both eyes; 300 simulated studies per setting, each with 1,000 bootstrap resamples. The median half-width of the 95% interval was 0.030 to 0.069 for the main outcome, 0.030 to 0.046 for C3 minus C2 and 0.037 to 0.054 for C2 minus C1. Mean estimates were within 0.004 of the true values. With no true difference (rho = 0 and g = 0), the interval for the main outcome excluded zero in 6% to 7% of simulated studies, slightly more than the nominal 5%. A true main outcome of 0.08 or larger in size was detected (interval excluding zero) in 75% to 100% of simulated studies, and one of 0.04 to 0.06 in 25% to 91%, depending on the setting. Smaller effects may therefore end inconclusive.
- **What the simulations showed about meaning:** in the simulation model, C2 minus C1 depended only on how alike a person's two eyes score (rho), and C3 minus C2 only on the shift shared by both eyes of affected people (g). The parts cancelled in some settings: for example, a main outcome of -0.005 with parts of 0.037 and -0.042 (rho 0.3, g 0.25, C2 0.85), and 0.006 with parts of 0.063 and -0.057 (rho 0.5, g 0.25, C2 0.65).
- No p-values are used for decisions. All secondary and sensitivity analyses are reported with intervals and labelled as such. Any analysis not listed here is labelled post hoc.

## 8. Sensitivity analyses

- S1. BRSET with all graded photographs (105 clear pairs), quality not restricted.
- S2. The whole procedure repeated with 5 other fold seeds; the spread of the combined main outcome is reported.
- S3. DINOv2 features in place of RETFound.
- S4. mBRSET eye score as the highest photograph score instead of the mean.
- S5. Combined values as the unweighted mean of the two datasets.
- **S6. Comparison 3 restricted to similar control people:** for each clear-pair person, only control people in the same fold with the same camera (BRSET: Canon or Nikon; mBRSET has one camera) and age within 5 years. Clear-pair people without a recorded age, or with no such control person in their fold, are left out of S6, and the numbers left out are reported. The main outcome and C3 minus C2 are recomputed with this C3.

## 9. Known limitations, stated in advance

- Few pairs; precision is limited (Section 7).
- Retinopathy in one eye only is probably milder on average; mBRSET is mostly mild. The comparison holds the diseased photographs fixed, but results may not apply to more severe disease.
- The "unaffected" eye may have early disease that was not graded. C3 minus C2 cannot separate this from recognition of the person.
- Two datasets from one country; one handheld camera in mBRSET.
- Frozen features with a linear classifier; fine-tuned models may behave differently.

## 10. Reporting

Reporting follows the CLAIM 2024 update (Tejani et al, Radiol Artif Intell 2024;6(4):e240300, doi 10.1148/ryai.240300) and STARD-AI (Sounderajah et al, Nat Med 2025;31(10):3283-3289, doi 10.1038/s41591-025-03953-8; correction Nat Med 2026;32(9):3493, doi 10.1038/s41591-026-04570-9). Some items of each (for example, reader studies) do not apply to an analysis of frozen features; those are marked not applicable in the checklists. Generative AI use (Claude and ChatGPT) is declared in the Methods. The analysis code (pf03 and pf04, with their tests on invented data) is posted with this protocol, and aggregate results after the analysis, on GitHub (github.com/samarth208/retinal-fm-vessel-probing, folder paper_f); no per-image or per-person data.

## 11. Changes

Any change after posting is dated, explained and listed here, with whether any score had been seen.

Order of work after posting: pf03 (mBRSET RETFound features), then pf04 (all analyses). Both notebooks are posted with this protocol.
