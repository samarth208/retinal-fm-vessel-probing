# Protocol amendment 2: a fine-tuned model as a prespecified check

**Paper 4: Does a retinal image classifier tell which eye has diabetic retinopathy? Amendment 2, dated 28 December 2026 (Pacific time). Posted before any fine-tuned model was trained in any dataset. The posting time is the time of the commit that adds this file.**

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360. Contact: samarthmishra208@gmail.com.

## 1. Why this amendment

All results so far use frozen features with a linear classifier. Classifiers in clinical use are usually fine-tuned. This amendment adds one check with a partly fine-tuned RETFound model, to see whether the conclusions of protocol version 1 and amendment 1 hold. It was decided after those results were known, and it is a declared extension. It does not change any registered result.

## 2. What was known when this amendment was written

- Original analysis (version 1, BRSET and mBRSET, one fold seed): C3 minus C1 0.056 (95% CI -0.010 to 0.123), inconclusive (commit 9d552f3 code; results in commit a16fa42).
- Replication (amendment 1, commit c50eb37; code commit 6cad4f6; results commit 5ce3866): ODIR-5K and DeepDRiD combined, 10 fold seeds, C3 minus C1 0.172 (0.136 to 0.210); ODIR-5K 0.113 (0.073 to 0.154), DeepDRiD 0.367 (0.297 to 0.437); the datasets disagree in size. C3 minus C2 0.184 (0.160 to 0.208); C2 minus C1 -0.012 (-0.034 to 0.009). With DINOv2 features, 0.080 (0.046 to 0.113) combined. Pooled over the four datasets, 0.150 (0.119 to 0.183).
- Messidor-2 has not been obtained. If it is obtained later, its linear analysis follows amendment 1 (including the dated count note before any score), and it is added to this check under the same settings.
- No fine-tuned model has been trained on any of these datasets by the author.

## 3. What stays the same

- Datasets, definitions of retinopathy, clear pairs and control people, photograph quality rules, folds (5 folds grouped by person, stratified by person type), eye score (mean logit of the eye's photographs), C1, C2 and C3 within dataset and fold, ties one half, the bootstrap of 2,000 resamples of people within each dataset with models not refit, the combination weighted by clear pairs, the agreement rule and the decision rule.
- The pf04 and pf09 functions for people, folds, comparisons, bootstrap and combination are used unchanged. Only the classifier that produces photograph scores changes.

## 4. The fine-tuned check (F1)

- **Model:** RETFound ViT-L/16 (RETFound_mae_natureCFP.pth), the same weights and preprocessing as the frozen analysis. The last 4 transformer blocks, the final norm and a new linear head on the class token are trained; all other weights stay frozen.
- **Training:** binary cross-entropy (retinopathy yes or no per photograph), AdamW, learning rate 1e-4 for the trained blocks and 1e-3 for the head, weight decay 0.05, batch size 32, mixed precision, 10 epochs with a cosine schedule after 1 warm-up epoch. Augmentation: random horizontal flip, rotation up to 10 degrees, and brightness and contrast changes up to 10%. Training seed 2027.
- **No tuning on held-out data:** the settings above are fixed now. No early stopping, no choice of epoch and no threshold use the held-out fold. The model of the last epoch is used.
- **Folds:** fold seed 2027 only. Fine-tuning for 10 seeds is beyond the available compute (about 45 GPU hours a week, at most 9.5 hours per notebook). This is a single-seed check, and the paper says so. In each dataset, one model per fold is trained on the other four folds, using the same photographs as the frozen analysis (adequate quality in BRSET and mBRSET; all graded photographs in DeepDRiD; no quality keyword in ODIR-5K).
- **Datasets and order:** ODIR-5K, DeepDRiD, BRSET, mBRSET (and Messidor-2 if obtained).
- **Results reported:** C1, C2, C3, C3 minus C1, C3 minus C2 and C2 minus C1 in each dataset; combined over ODIR-5K and DeepDRiD; combined over BRSET and mBRSET; and the eye-level AUROC of each dataset, averaged over folds, to show that fine-tuning changed the classifier. Every result is reported, whatever its direction.
- **Interpretation, stated now:** F1 is a check, not a new main result. If its intervals lead to the same verdicts as the frozen analysis, the conclusions hold for this fine-tuned model. If a verdict changes, the paper says so in the Abstract and Discussion.

## 5. Expected precision and compute

No new simulation was run. With one fold seed, precision is expected to be similar to the single-seed sensitivity analyses of the original analysis, and the estimate may move between seeds by about as much as it did there (0.024 to 0.084). Before the full run, the time of one training epoch is measured on one fold of ODIR-5K; this timing run computes no score for held-out photographs. If the full run would exceed 9.5 hours in one notebook, datasets are split across notebooks. The settings do not change.

## 6. Order of work after posting

1. Write the fine-tuning notebook (pf10) and a test on invented data with a small model; post both before any score is computed.
2. Timing run (no held-out scores).
3. Run F1 dataset by dataset and report every result.
