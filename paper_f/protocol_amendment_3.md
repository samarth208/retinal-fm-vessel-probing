# Protocol amendment 3: Messidor-2 count note

**Paper 4: Does a retinal image classifier tell which eye has diabetic retinopathy? Amendment 3, written 28 December 2026 (Pacific time). Posted before any Messidor-2 photograph was scored or used to train a model. The posting time is the time of the commit that adds this file.**

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360. Contact: samarthmishra208@gmail.com.

## 1. Why this note

Amendment 1 (section 4.3) includes Messidor-2 only if the author obtains the images and the left/right pair list from ADCIS under its licence, and a dated note with the clear-pair and control counts is posted before any Messidor-2 score is computed. This is that note. Amendment 2 adds Messidor-2 to the fine-tuned check under the same settings.

## 2. Data obtained

- Images and the left/right pair list (messidor-2.csv) from ADCIS, downloaded by the author under the ADCIS licence and kept in a private Kaggle dataset. The images are not redistributed.
- Grades: adjudicated ICDR grades and gradability from Krause et al (2018), Google Brain "MESSIDOR-2 DR Grades" on Kaggle, licence CC0.
- Files as received: IMAGES.zip.001 to .003 (734,003,200 bytes each), IMAGES.zip.004 (253,175,547 bytes), messidor-2.csv (38,423 bytes), messidor_data.csv (48,083 bytes).

## 3. Counts from labels only

Notebook "pf11 messidor2 label count" (CPU, internet off). It rebuilt the split archive and counted from the grade file and the pair list. No photograph was opened or scored.

- 1,748 photographs (1,058 PNG, 690 JPEG), 874 examinations of two eyes each. Every photograph in the pair list has a grade and is in the archive.
- An eye's grade is the adjudicated ICDR grade of its photograph. An examination is left out if either photograph is ungradable: 4 examinations.
- **Clear pairs (retinopathy, grade 1 or higher, in exactly one eye): 119.** Worse eye mild 96, moderate 23, severe or proliferative 0.
- **Control people (grade 0 in both eyes): 447.**
- Retinopathy in both eyes: 304.

## 4. Points fixed now, before any score

- **Person.** The pair list gives no patient identifier, so each examination is treated as one person. If a patient was examined more than once, that patient counts more than once; this is stated as a limitation.
- **Participants.** Messidor-2 was collected for diabetic retinopathy studies. The files record no diabetes status per person, but control people are expected to have diabetes, unlike in ODIR-5K.
- **R4 (similar control people by age) is not possible for Messidor-2,** because the files obtained record no age. Amendment 1 said that Messidor-2 records age; that was wrong. R4 is run in ODIR-5K only.
- **Code.** Messidor-2 uses the posted pf08 feature extraction (RETFound primary, DINOv2 as check R3) and the posted pf09 analysis, 10 fold seeds, with only a loader added for these files. The loader is posted, with a label-only count check of 119 clear pairs and 447 control people, before it is run on scores.
- **Results.** Messidor-2 is reported separately. The main result of amendment 1, C3 minus C1 in the new datasets alone, is reported for all three new datasets combined, weighted by clear pairs, beside the value already posted for ODIR-5K and DeepDRiD (commit 5ce3866). The pooled secondary analysis adds Messidor-2. The disagreement rule of amendment 1 applies to each pair of datasets.
- **Fine-tuned check (amendment 2).** Messidor-2 is added with the same settings and fold seed 2027.
- No precision simulation was run for these counts.

## 5. What was known when this note was written

All results listed in amendment 2, and the fine-tuned check in three datasets (ODIR-5K, DeepDRiD and mBRSET; BRSET was still running). No Messidor-2 photograph has been scored by the author, and no model has been trained on Messidor-2.
