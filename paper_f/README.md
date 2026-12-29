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
| `protocol_amendment_1.md` | Amendment 1 (commit c50eb37): replication in ODIR-5K and DeepDRiD, posted before any photograph of these datasets was downloaded or scored |
| `pf06_replication_counts.py`, `pf07_precision_simulation.*` | Label-only counts and precision simulation for the replication |
| `pf08_replication_features_gpu.py` | RETFound and DINOv2 features for ODIR-5K and DeepDRiD, after a consistency check on 64 BRSET photographs |
| `make_pf09.py`, `mock_test_pf09.py` | Replication analysis (pf09), BRSET and mBRSET with 10 fold seeds (pf09b) and pooled analysis (pf09c), with tests on invented data; posted in commit 6cad4f6 before any score |
| `pf09_results_from_log.csv` | Replication results: C3 minus C1, its parts and C1 to C3 by dataset, primary and R1 to R5, means over 10 fold seeds, with 95% bootstrap intervals |
| `pf09b_results_from_log.csv` | BRSET and mBRSET rerun with the 10 fold seeds (input to the pooled analysis only) |
| `pf09c_pooled_from_log.csv` | Pooled secondary analysis over the four datasets |

Original analysis (protocol version 1, combined over BRSET and mBRSET): C3 minus C1 = 0.056 (95% CI -0.010 to 0.123), inconclusive under the protocol's rule. C3 minus C2 = 0.074 (0.027 to 0.122); C2 minus C1 = -0.018 (-0.069 to 0.038). This remains the registered result of version 1.

Replication (amendment 1, ODIR-5K and DeepDRiD combined, 10 fold seeds): C3 minus C1 = 0.172 (0.136 to 0.210); C3 minus C2 = 0.184 (0.160 to 0.208); C2 minus C1 = -0.012 (-0.034 to 0.009). ODIR-5K 0.113 (0.073 to 0.154), DeepDRiD 0.367 (0.297 to 0.437); the two datasets disagree in size. Control people in ODIR-5K and DeepDRiD have no recorded diabetes status, as stated in advance in the amendment. Pooled over four datasets (secondary): 0.150 (0.119 to 0.183).

The notebooks run on Kaggle with BRSET and mBRSET from PhysioNet attached (ODIR-5K from Kaggle and DeepDRiD from GitHub for the replication); access requires PhysioNet credentials and the data use agreements. No image, per-image value or per-person value is included here. Results are aggregates; groups of 1 to 9 are shown as <10, and categories are merged where a small group could be worked out by subtraction.
