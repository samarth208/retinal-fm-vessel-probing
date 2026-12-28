# Protocol amendment 1: replication in ODIR-5K, DeepDRiD and Messidor-2

**Paper 4: Does a retinal image classifier tell which eye has diabetic retinopathy? Amendment 1, dated 28 December 2026. Posted before any model was trained or any photograph was scored in ODIR-5K, DeepDRiD or Messidor-2. The posting time is the time of the commit that adds this file.**

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360. Contact: samarthmishra208@gmail.com.

## 1. Why this amendment

The analysis registered in protocol version 1 (commit 20a59e7) has been run in BRSET and mBRSET. Its main result was **inconclusive**. Combined over the two datasets, C3 minus C1 was **0.056 (95% CI -0.010 to 0.123)**; it was 0.077 (-0.012 to 0.169) in BRSET and 0.033 (-0.065 to 0.133) in mBRSET, and the datasets did not disagree. C3 minus C2 was 0.074 (0.027 to 0.122) and C2 minus C1 was -0.018 (-0.069 to 0.038). Over five other fold seeds, the combined main outcome ranged from 0.024 to 0.084. These results stand as reported; this amendment does not change them.

The interval was wide because only 158 people had retinopathy in one eye. This amendment adds a replication in three further datasets with both eyes graded, decided after the first result was known. It is a declared extension, not part of the original plan.

## 2. What was known when this amendment was written

Counts from label files only (notebook pf06; log Paper_F_Experiment_Log.md, 28 December 2026). No image was opened, no feature value was read and no model was run in the new datasets.

- **ODIR-5K** (3,500 people with per-eye diagnostic keywords): 437 clear pairs, 250 of them with the other eye labelled "normal fundus" only; worse eye mild 243, moderate 174, severe or proliferative 10, retinopathy of unstated grade 10. Control people (no retinopathy keyword in either eye, no image-quality keyword): 2,366.
- **DeepDRiD** (500 people, two photographs per eye, one grade per eye): with all graded photographs, 131 clear pairs (worse eye mild 80, moderate 34, severe or proliferative 17) and 161 control people; with photographs of acceptable quality only, 33 clear pairs and 36 control people.
- **Messidor-2**: 1,748 photographs with adjudicated grades (Krause et al, CC0), 1,744 gradable. Clear pairs cannot be counted from the grades alone, because the pairing of the two eyes is in a spreadsheet that comes only with the image download from ADCIS under its licence.
- RETFound's colour fundus pretraining used MEH-MIDAS and Kaggle EyePACS (Zhou et al, Nature 2023); none of the three datasets was used. EyePACS is not used because its Kaggle rules limit use to the competition and RETFound was pretrained on it.

## 3. What stays the same

- **Code:** the pf04 functions for folds, the classifier, eye scores, the three comparisons, the bootstrap and the combination are used unchanged. Added are only loaders for the new datasets, the fold-seed averaging below and the new sensitivity analyses. The code and its tests on invented data are posted before any score is computed.
- **Features:** RETFound (ViT-L/16, RETFound_mae_natureCFP.pth, class token, 1,024 values, same preprocessing) is primary; DINOv2 (ViT-L/14) is the check. Both are extracted for the new datasets with the pf03 code, after the same consistency check on 64 BRSET photographs (cosine similarity above 0.999).
- **Classifier and cross-validation:** logistic regression with L2 penalty on standardized features, penalty from {0.01, 0.1, 1, 10} by inner grouped cross-validation; 5 folds grouped by person and stratified by person type; separately in each dataset; no model trained on more than one dataset.
- **Outcomes C1, C2 and C3**, within dataset and fold, ties 0.5; bootstrap of 2,000 resamples of people within each dataset; models not refit within the bootstrap.
- **Decision rule:** a 95% interval entirely above zero means that the usual comparison overstates the ability to tell which eye is diseased; entirely below zero, that it understates it; an interval that includes zero is reported as **inconclusive**, not as no difference.

## 4. What is new

### 4.1 Fold seeds, fixed now

In the first analysis the combined main outcome moved from 0.024 to 0.084 between fold seeds. In the replication, every quantity is computed for **10 fold seeds (2027 and 1 to 9)** and averaged over them. In each bootstrap resample, people are drawn once, the quantity is computed with the same resample for each seed, and the 10 values are averaged; the interval is the 2.5th and 97.5th percentiles of these averages. The number of seeds is not changed after any score is seen.

### 4.2 Main result

**C3 minus C1 in the new datasets alone**, combined as the mean weighted by the number of clear pairs analysed in each dataset, with intervals from resampling people within each dataset. Each dataset is also reported separately.

**Second named result:** C3 minus C2, in the same way. C2 minus C1, C1, C2 and C3 are always reported.

**Agreement between the new datasets:** two datasets disagree if their main values have opposite signs and at least one interval excludes zero, or if the interval of their difference excludes zero. Disagreement is stated plainly in the Abstract and Results.

**Secondary:** the same quantities pooled over all included datasets, BRSET and mBRSET included, weighted by clear pairs. For this, BRSET and mBRSET are rerun with the same 10 fold seeds. The original single-seed BRSET and mBRSET results remain the registered result of version 1.

### 4.3 Datasets

**ODIR-5K** (Kaggle copy andrewmvd/ocular-disease-recognition-odir5k, original training images, 3,500 people).
- An eye has retinopathy if its keywords contain a diabetic retinopathy term (mild, moderate or severe nonproliferative retinopathy, proliferative diabetic retinopathy, or diabetic retinopathy of unstated grade); "hypertensive retinopathy" and other retinopathies do not count. An eye is left out if its keywords include "low image quality", "no fundus image" or "optic disc photographically invisible". These rules were tested on example keywords before counting (pf06).
- **Stated in advance:** ODIR-5K records no diabetes status, so control people may not have diabetes. Eyes of people without diabetes may look less like retinopathy than eyes of people with diabetes, which could raise C3, and with it C3 minus C1 and C3 minus C2. ODIR-5K labels come from diagnostic keywords written by readers, not from a standard grading protocol, and severity is coarser than an ICDR grade. ODIR-5K has one photograph per eye and no camera field.
- Licence: none was stated by the source; the Kaggle copy says the licence was not specified. This is reported in the paper.

**DeepDRiD** (GitHub deepdrdoc/DeepDRiD, CC BY-SA 4.0; regular fundus photographs of 500 people).
- **Primary: all graded photographs** (131 clear pairs). Only 938 of 2,000 photographs are rated of acceptable quality, which leaves 33 clear pairs. This choice was made from the counts above, before any score.
- An eye's grade is the grade given to that eye; its score is the mean over its two photographs (macula- and disc-centred).
- Participants came from diabetes screening programmes and an ophthalmology outpatient clinic; diabetes status is not recorded per person, so the caveat on control people above applies here too.

**Messidor-2** (ADCIS, all participants examined for diabetic retinopathy; adjudicated grades from Krause et al, CC0).
- Included only if the author obtains the images and the pairing spreadsheet from ADCIS under its licence **and** a dated note with the clear-pair and control counts is posted before any Messidor-2 score is computed. Otherwise it is left out, and the paper says so.
- An eye's grade is the adjudicated ICDR grade of its photograph; ungradable photographs are left out.

### 4.4 Sensitivity analyses (replication)

- **R1. ODIR-5K, other eye fully normal:** clear pairs restricted to those whose unaffected eye is labelled "normal fundus" only (250 pairs).
- **R2. DeepDRiD, acceptable quality only** (33 clear pairs, 36 control people); eye scores from acceptable photographs only.
- **R3. DINOv2 features** in place of RETFound.
- **R4. Similar control people:** comparison 3 restricted to control people in the same fold with age within 5 years (ODIR-5K and Messidor-2 record age; DeepDRiD does not, and is left out of R4).
- **R5. Unweighted mean** of the new datasets.

## 5. Expected precision

Simulation pf07 (no data; pf07_precision_simulation.py and .csv), with the model of the version 1 simulation (pf02): normal scores; a share rho of score variance shared by a person's two eyes (0, 0.3 or 0.6); a shift g shared by both eyes of people with retinopathy (0 or 0.25 score standard deviations); true C2 of 0.65 or 0.80; 5 folds; 437 clear pairs and 2,366 control people (ODIR-5K) and 131 and 161 (DeepDRiD), both eyes of each control person; 150 simulated studies per setting, each with 1,000 resamples within each dataset; seed 2027. Messidor-2 is not included, because its counts are unknown. The simulation has no model training, so it does not show the effect of averaging over fold seeds.

- Median half-width of the 95% interval for the main outcome, combined: **0.025 to 0.037** (version 1: 0.030 to 0.069). ODIR-5K alone: 0.028 to 0.042. DeepDRiD alone: 0.057 to 0.084.
- C3 minus C2: 0.019 to 0.025. C2 minus C1: 0.021 to 0.027.
- Mean estimates were within 0.003 of the true values.
- With no true difference (rho = 0 and g = 0), the interval excluded zero in 5% to 6% of simulated studies.
- A true main outcome of 0.043 or larger in size was detected (interval excluding zero) in 80% to 100% of simulated studies; one of 0.027 to 0.036 in 35% to 53%; one of 0.003 to 0.016 in 5% to 15%.
- The first study's point estimate, 0.056, lies in the range that the replication would detect in most simulated studies.

## 6. Order of work after posting

1. Download DeepDRiD photographs to a private Kaggle dataset; the author obtains Messidor-2 from ADCIS if he chooses to.
2. Extract RETFound and DINOv2 features for the new datasets (pf08), after the consistency check.
3. Post the analysis code (pf09) and its tests on invented data.
4. Run pf09 and report every result, whatever its direction.
