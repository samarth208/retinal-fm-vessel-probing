# Paper 4: does a retinal image classifier tell which eye has diabetic retinopathy?

`protocol.md` was posted before any model was trained or any photograph was scored; the commit that adds it gives the posting time.

| File | Purpose |
|---|---|
| `protocol.md` | Study protocol (version 1) |
| `make_pf03.py` | Builds `pf03_mbrset_retfound_features_gpu.ipynb`: RETFound features for mBRSET |
| `make_pf04.py` | Builds `pf04_which_eye_analysis_cpu.ipynb`: all analyses in the protocol |
| `mock_test_pf04.py` | Tests the analysis notebook on invented data with known answers |

The notebooks run on Kaggle with BRSET and mBRSET from PhysioNet attached; access requires PhysioNet credentials and the data use agreements. No image, per-image value or per-person value is included here. Results will be aggregates, with groups of 1 to 9 shown as <10.
