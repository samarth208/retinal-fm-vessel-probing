# Paper 4: does a retinal image classifier tell which eye has diabetic retinopathy?

`protocol.md` was posted before any model was trained or any photograph was scored; the commit that adds it (20a59e7) gives the posting time. The analysis code followed in commit 9d552f3, before any score was printed.

| File | Purpose |
|---|---|
| `protocol.md` | Study protocol (version 1) |
| `make_pf03.py` | Builds `pf03_mbrset_retfound_features_gpu.ipynb`: RETFound features for mBRSET |
| `make_pf04.py` | Builds `pf04_which_eye_analysis_cpu.ipynb`: all analyses in the protocol |
| `mock_test_pf04.py` | Tests the analysis notebook on invented data with known answers |
| `pf05_characteristics_cpu.py` | Added after the results, descriptive: participant characteristics and flow counts from the label files |
| `pf04_results_from_log.csv` | Aggregate results of pf04: main outcome (C3 minus C1), its parts and C1 to C3 by dataset, for the primary, severity and sensitivity analyses, with 95% bootstrap intervals |
| `pf04_secondary_from_log.csv` | Secondary outcomes: adjusted score difference, eye-level AUROC, person-only model |
| `pf05_characteristics_public.csv` | Participant characteristics and flow counts |

Main result (combined over BRSET and mBRSET): C3 minus C1 = 0.056 (95% CI -0.010 to 0.123), inconclusive under the protocol's rule. C3 minus C2 = 0.074 (0.027 to 0.122); C2 minus C1 = -0.018 (-0.069 to 0.038).

The notebooks run on Kaggle with BRSET and mBRSET from PhysioNet attached; access requires PhysioNet credentials and the data use agreements. No image, per-image value or per-person value is included here. Results are aggregates; groups of 1 to 9 are shown as <10, and categories are merged where a small group could be worked out by subtraction.
