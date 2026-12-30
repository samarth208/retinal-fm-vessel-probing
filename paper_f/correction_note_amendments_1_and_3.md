# Correction note to protocol amendments 1 and 3

**Paper 4: Does a retinal image classifier tell which eye has diabetic retinopathy? Correction note, written 29 December 2026 (Pacific time). The posting time is the time of the commit that adds this file. The files it corrects (protocol_amendment_1.md, protocol_amendment_3.md) are not changed.**

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360. Contact: samarthmishra208@gmail.com.

## 1. Earlier use of ODIR-5K and Messidor-2 photographs

Amendment 1 says it was posted "before any model was trained or any photograph was scored in ODIR-5K, DeepDRiD or Messidor-2". Amendment 3 says that "no Messidor-2 photograph has been scored by the author". Both statements hold for this study only, and should have said so:

- Before this study, the author had scored ODIR-5K photographs in work submitted to IEEE JBHI, and Messidor-2 photographs in an earlier project. Both were for different questions.
- In neither had a comparison between a person's two eyes been made, and none of the quantities of this protocol (C1, C2, C3 or their differences) had been computed in any dataset.
- Within this study, no ODIR-5K or Messidor-2 photograph was scored before the amendment that covers it was posted.

## 2. When Messidor-2 was requested

Messidor-2 was requested from ADCIS after the ODIR-5K and DeepDRiD results of this study were known. It was included under the rule in amendment 1 (section 4.3), which was posted before those results: Messidor-2 is used only if its images and pair list are obtained and a dated note with the label-only counts is posted before any Messidor-2 score (amendment 3). The main result over ODIR-5K and DeepDRiD alone, posted before Messidor-2 was obtained (commit 5ce3866), is 0.172 (95% CI 0.136 to 0.210). The paper reports it beside the three-dataset value.

## 3. Two post hoc checks in ODIR-5K, declared before they are run

These checks were not in the protocol or the amendments. They are labeled post hoc in the paper. The classifier, the folds and the 10 fold seeds are those of the posted primary analysis (pf09); only the people compared change. Code: make_pf14.py (SHA-256 starts 9f7de9e5f8a4c9bb), which builds pf14_odir_posthoc_cpu.ipynb (f04eefd846dca53d), with tests on invented data in mock_test_pf14.py (44665ed9c0a7a47a).

- **P1. Normal fellow eyes and normal controls.** As R1 (clear pairs whose unaffected eye is labeled "normal fundus" only), with control people also limited to those whose two eyes are both labeled "normal fundus" only. This addresses controls whose eyes carry other diagnoses.
- **P2. No laser keyword in an eye without retinopathy.** People with a keyword containing "laser" in an eye without a retinopathy keyword are left out: clear pairs whose unaffected eye has such a keyword, and control people with such a keyword in either eye. They are left out both as diseased eyes and as comparison eyes. This addresses treated disease in eyes labeled without retinopathy.

Counts from labels only (Kaggle notebook "pf14a odir posthoc counts", CPU, internet off; no feature read, no score computed):

- All: 437 clear pairs and 2,366 control people (as in amendment 1).
- P1: 250 clear pairs; 1,001 control people with both eyes "normal fundus" only.
- P2: fewer than 10 clear pairs and 15 control people have a laser keyword; 434 clear pairs and 2,351 control people are kept. Keyword parts containing "laser", over all eyes: "laser spot" 95, "post retinal laser surgery" 18, "post laser photocoagulation" 10, "fundus laser photocoagulation spots" fewer than 10.

Each check reports C1, C2, C3, C3 minus C1, C3 minus C2 and C2 minus C1 with 95% percentile bootstrap intervals (2,000 resamples of the kept people), as in the primary analysis. No decision rule applies to them.

## 4. What was known when this note was written

All results of the protocol and amendments 1 to 3, including the fine-tuned check in all five datasets. No P1 or P2 score had been computed.
