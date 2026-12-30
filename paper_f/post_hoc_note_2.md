# Post hoc note 2: ODIR-5K audit, Messidor-2 cohorts and eye-level AUROC

**Paper 4: Does a retinal image classifier tell which eye has diabetic retinopathy? Note dated 30 December 2026 (Pacific). Posted before any check below was run beyond counts from labels and image files. The posting time is the time of the commit that adds this file.**

## 1. Why

An external review of manuscript draft 10 asked for an audit of ODIR-5K (patient identifiers, file names, photographs shared between people, folds), for the Messidor-2 analysis within the examinations whose participants ADCIS describes as diabetic patients, and for the eye-level AUROC of the frozen classifier in the replication datasets. These checks were not in the protocol or its amendments. They are post hoc, are labeled so in the paper, and change no registered result.

## 2. What is held fixed

The classifier, folds, fold seeds (2027 and 1 to 9), photograph scores and bootstrap (2,000 resamples of people within each dataset) are those of the posted primary analyses: frozen RETFound features and logistic regression, as in pf09 (ODIR-5K, DeepDRiD) and pf12 (Messidor-2). The posted notebooks run unchanged after a SHA-256 check (pf09_replication_analysis_cpu.ipynb 7f4c62165aeb6e5c; pf12_messidor2_analysis_cpu.ipynb 0204a1bd3da9414a). No model is refit. The checks change only which people are compared, or summarize the same scores as an AUROC. Dropped people take no part as diseased eyes or as comparison eyes; bootstrap draws are made only among the people kept.

## 3. Checks

**ODIR-5K audit (pf15a).** From labels and image files only (done before this note; Section 4): number of rows and distinct patient IDs; whether each row's file names are "<ID>_left.jpg" and "<ID>_right.jpg"; listed photographs without an image file; groups of identical image files (SHA-256 of the file bytes), across different patient IDs and within one patient. After this note: pairs of photographs of different patient IDs whose RETFound features have cosine similarity of at least 0.999 (the threshold of the feature re-encoding check), and, for each fold seed, how many pairs of people who share a photograph (identical file or features at or above the threshold) fall in different folds.

**P3.** The primary ODIR-5K analysis (10 fold seeds) with every person who shares a photograph with another patient ID, by either rule above, left out of the comparisons. If there is no such person, P3 is not run and the paper says so.

**P4 and P5.** The primary Messidor-2 analysis (10 fold seeds) within the Messidor-Extension examinations (JPG files; ADCIS: diabetic patients recruited at Brest University Hospital, October 2009 to September 2010) (P4) and within the Messidor-Original examinations (PNG files) (P5), with diseased eyes, fellow eyes and control people all from the same cohort. Each is estimated only if it has at least 20 clear pairs. The difference P4 minus P5 is reported, from independent resamples of the two disjoint cohorts.

**P6.** The eye-level AUROC of the frozen RETFound classifier in ODIR-5K, DeepDRiD and Messidor-2, defined as in the original analysis (all graded eyes, AUROC within each fold averaged over folds), averaged over the 10 fold seeds, with a percentile bootstrap interval over people (the same draws for every seed).

All results are reported whatever they show. Quantities and decision rules are those of the main analyses: C3 minus C1 (main), C3 minus C2, C2 minus C1, C1, C2, C3, each with its 95% interval; an interval that includes zero is inconclusive.

## 4. Counts from labels and image files (before any feature was read or score computed)

ODIR-5K (notebook pf15a, MODE 'counts'): 3,500 rows and 3,500 distinct patient IDs; 7,000 photographs listed; no row whose file names differ from "<ID>_left.jpg" and "<ID>_right.jpg"; no listed photograph without an image file; no group of identical image files, either across different patient IDs or between the two eyes of one patient. The labels reproduced the posted 437 clear pairs and 2,366 control people.

Messidor-2 (notebook pf15b, MODE 'counts'): 874 examinations, 529 Messidor-Original and 345 Messidor-Extension, none with mixed file types. Messidor-Extension: 44 clear pairs and 251 control people. Messidor-Original: 75 clear pairs and 196 control people. These sum to the posted 119 and 447. Both cohorts have at least 20 clear pairs.

## 5. Code

make_pf15.py (SHA-256 13777c3b3d6c781d) builds pf15a_odir_audit_cpu.ipynb (b016acdc487215a7) and pf15b_messidor2_cohorts_cpu.ipynb (cc92d94673e60974). mock_test_pf15.py (a6a8653fefe0fe25) runs both on synthetic data; all checks passed (counts mode reads no feature and computes no score; planted identical files and near-identical features are found; with nobody dropped, the P3 and P4 machinery reproduces the primary analysis exactly; C1 equals a direct mean over the kept clear pairs; cohort counts; AUROC equals an independent computation; the minimum of 20 clear pairs is applied). The counts above came from these notebooks in MODE 'counts'; the checks will be run in MODE 'full' after this note is posted.

## 6. Other change posted with this note

The public table of participant characteristics (pf05_characteristics_public.csv) gave the mBRSET worse-eye severity of clear pairs as "35 / 36 / <10" with 75 clear pairs, so the masked count could be worked out by subtraction. It now gives mild / moderate or worse (BRSET 23 / 60; mBRSET 35 / 40), as Table S2 of the supplement does, and the number of mBRSET control people with a recorded age as all but <10. The earlier version remains in the repository history.
