# Paper C: Experiment Log

Working title: Biology or Measurement? How Fundus Pigmentation Affects AI-Derived Retinal Vascular Biomarkers
Started: 2026-12-05 15:37 PST (log created). Author: Samarth Mishra (independent researcher).

---

## START HERE (read first in every new session)

### 1. What this project is
We test whether fundus colour (melanin pigmentation, lens yellowing) changes AutoMorph's vessel measurements when the vessels themselves are held fixed, and whether any error is big enough to change scientific conclusions. Three essential experiments:
- **B (recolouring, anatomy fixed):** ~300 BRSET images x conditions, re-run AutoMorph, measure change.
- **C (manual tracing):** FIVES + DR HAGIS, does AutoMorph's error against manual vessel tracing change with pigment score (RPS)?
- **G (consequences):** apply the per-unit-colour sensitivity from B to real BRSET colour, recompute vessel associations (age, diabetes, DR) and a simulated two-population comparison.
Supporting: A (RPS vs features in BRSET), quality-rejection by pigment, optional D/E/F.

### 2. User preferences (carried over from Paper B, still binding)
- Never wait or poll on Kaggle: launch, then stop; the user reports when a run is done.
- Log EVERY notebook's exact outputs here, every time, including small fix-up runs.
- Push to GitHub after basically every update. Repo stays PRIVATE until the user says otherwise.
- No BRSET per-image data on GitHub (PhysioNet DUA). Aggregates only.
- User email is private. Never enter passwords.
- No em dashes in any writing. Be honest about mistakes and novelty; never overstate.
- GPU hours are limited (Kaggle ~45 GPU-h/week, 12 h session cap; plan for <= 9.5 h per notebook).
- Ask before stopping user-visible runs. Use `date` (PST) for log timestamps. Compute counts with code, not by hand.
- Time estimates must come from real timings (Paper B mistake #12).

### 3. Decision record
- 2026-12-05 ~15:30 PST: user decided Paper B will NOT be a standalone paper ("I dont want paper b to be its own paper. Just focus on doing paper C"). Paper B assets (BRSET pipeline, AutoMorph outputs for 2,425 images, 145-image perturbation reliability set, bootstrap code, embeddings) are reused here. Consequence: Paper C must describe the repeatability set and its method in full (Methods or Supplement), because there is no Paper B to cite.
- GitHub: Paper C lives in the same private repo (samarth208/retinal-fm-vessel-probing) under `paper_c/` for now. Can be split into its own private repo later if the user wants.

### 4. Assets reused from Paper B (paths in Paper_B/ and on Kaggle user samarthmishra208)
- BRSET v1.0.1 on Kaggle: /kaggle/input/datasets/samarthmishra208/brset-brazilian-multilabel-ophthalmological/a-brazilian-multilabel-ophthalmological-dataset-brset-1.0.1/fundus_photos
- Superset rule: adequate.sample(n=6000, random_state=2026); analysis set = first 2,500; 2,425 with AutoMorph macula-centred features (train 1,732 / val 350 / test 343).
- AutoMorph commit 9a953e5edfa419b454e9fb7b06235eb413828d05 (= current main, checked 2026-12-05).
- Real timings: AutoMorph M0 to M2 on GPU 12.3 s per input (T4); M3 features 4 to 7 s per image on 4 CPUs.
- Reliability set: first 150 analysis images x (original, JPEG q95 re-encode, hflip, rot3); 145 usable originals. Mean r per target in Paper_B/results/pb04_v1/pb04_v1_log_clean.txt (vessel density 0.9857, fractal dimension 0.9892, arteriolar width 0.9511, arteriolar tortuosity 0.7343).
- Kaggle notebooks for AutoMorph (pb02v3-segmentation-full-save-gpu, pb02d-v3-features-cpu-shard0..3) and patient-clustered bootstrap (pb04-analysis-cpu).

---

## Open checks (task #12), 2026-12-05

### OC1. AutoMorph preprocessing (read from the public repo at commit 9a953e5, via GitHub raw files)
This decides how the recolouring experiment can and cannot work.

- **M0 (crop):** `fundus_prep.get_mask` converts to grey, min-max normalises (`cv2.normalize(..., NORM_MINMAX)`), then thresholds at `max(5, mean/3 - 5)`. Fairly robust to global brightness; very dark images could still mis-crop.
- **M1 (quality):** single (not per-channel) z-score over pixels > 0: `(img - mean)/std` with one mean and std across all channels. Invariant to a global gain, NOT invariant to a change in channel balance (hue).
- **M2 binary vessel segmentation** (`M2_Vessel_seg/dataset.py`, class `SEDataset_out`, used at inference with `--pre_threshold=40.0`): per-image, PER-CHANNEL z-score over pixels whose red value > 40:
  `mean_value=np.mean(img_array[img_array[...,0] > pthrehold],axis=0)`; `std_value=np.std(...)`; `img_array=(img_array-mean_value)/std_value`.
  Consequence: any per-channel gain or offset (the first-order effect of melanin or lens absorption) is cancelled exactly, apart from (a) which pixels pass the red > 40 threshold, (b) 8-bit quantisation and clipping, (c) JPEG, (d) noise. Binary-map features (vessel density, fractal dimension, mean width) are therefore expected to be insensitive to pure recolouring and sensitive only through noise, quantisation and the threshold mask.
- **M2 artery/vein segmentation** (`M2_Artery_vein/scripts/dataset.py`, classes `LearningAVSegData` and `LearningAVSegData_OOD`, identical at train and test):
  `mean=np.mean(img_array[img_array[...,0] > 00.0],axis=0)`; `std=np.std(img_array[img_array[...,0] > 00.0],axis=0)`; `img_array=(img_array-1.0*mean)/1.0*std`.
  By Python precedence this is `((img - mean) / 1.0) * std`: the image is MULTIPLIED by its per-channel standard deviation, not divided. The A/V networks (`Generator_main`, `Generator_branch`) use BatchNorm2d (5 instances in model.py, 0 InstanceNorm), which uses fixed running statistics at inference. So a channel darkened by a factor k reaches the network scaled by about k squared (k for the pixel values, k for the std). Example: k = 0.7 gives input amplitude about 0.49 of the original.
  Consequence: artery/vein-derived features (arteriolar and venular width, arteriolar and venular tortuosity, CRAE, CRVE, AVR) are mechanistically expected to be sensitive to fundus darkening and to channel balance, even with anatomy fixed.
- **M3 (features):** `create_datasets_macular_centred.py` reads `binary_vessel/macular_centred_binary_skeleton` for vessel-level features and `artery_vein/macular_centred_artery_skeleton` / `..._vein_skeleton` for arteriolar and venular features. So the two feature families come from the two differently preprocessed networks.
- **Checked 15:45 PST:** the A/V networks take the image only (`net_G_A_k(imgs)`, `net_G_V_k(imgs)`, `net_G_k(imgs, A_part, V_part)` in `M2_Artery_vein/test_outside.py`), an ensemble of several generators whose softmax outputs are summed; the binary vessel map is not an input. So the A/V branch sees the std-multiplied image directly.
- **Not yet checked:** the disc-cup network (lwnet) preprocessing (uses a torchvision-style Normalize; constants not yet read); whether the `* std` multiplication was intended (a likely bug, but we only describe it as "the code as released").

What this changes in the design:
1. Two pre-specified families with opposite predictions: binary-vessel features (expected robust to colour) vs artery/vein features (expected sensitive). This is a mechanistic, pre-registrable hypothesis, stronger than a generic "does colour matter".
2. A **gain-only control** (darken all channels equally, no hue change, luminance matched to the melanin condition) is essential: it isolates the A/V gain mechanism from hue.
3. A **noise-only control** (re-save with the same noise and JPEG as the melanin condition, no colour change) is essential: it isolates quantisation/noise effects that would otherwise be mistaken for colour effects in the binary-vessel family.
4. Recolouring must be done in linear (de-gamma) space with photon noise and 8-bit + JPEG re-quantisation, otherwise the binary-vessel family is null by construction.

### OC2. RPS (Rajesh et al. 2025, Nature Communications; code github.com/uw-biomedical-ml/retinal-pigmentation-score, BSD-2-Clause, last push 2024-03-20)
- `extract_pigmentation.py`: crops with AutoMorph M1 crop info, builds a mask from the AutoMorph vessel map and disc segmentation, adds pixels below the 0.5th grey percentile, dilates (4 x size/600 iterations), takes the remaining background, converts to CIE Lab, stores the median L, a, b.
- `fit_RPS_normalizer.py`: fits a 2-component PCA on (a, b) only; RPS = first component (sign flipped if both loadings positive). L (lightness) is not used.
- Consequences: (1) RPS is colour only, not brightness, as the user's notes said. (2) RPS is dataset-relative (PCA fitted on the dataset), so the PCA must be fitted ONCE on original BRSET images and then frozen for every condition and dataset. (3) RPS depends on AutoMorph masks; for recoloured copies we use the ORIGINAL image's masks (anatomy is identical), so segmentation changes cannot leak into the pigment score.

### OC3. BRSET fields (PhysioNet pages for v1.0.1 and v1.0.2, read 2026-12-05)
- Our Kaggle copy is v1.0.1. Columns include patient_age, patient_sex, camera, comorbidities (free text; v1.0.1 changed "SAH" to "hypertension"), diabetes, diabetes_time, insulin_use, DR_ICDR, DR_SDRG, hypertensive_retinopathy, quality fields, nationality.
- No race or ethnicity field in any version (v1.0.2, 2026-07-27, only fixed exam_eye and typos). The paper is framed on pigmentation (RPS), not ethnicity.
- Hypertension: usable from `comorbidities` text (needs a fixed, pre-registered parsing rule).
- Resolution/field of view per camera: not on the page; read from image files in the pilot notebook.

### OC4. FIVES (Jin et al. 2022, Sci Data, doi 10.1038/s41597-022-01564-3)
- 800 images, 200 each normal / AMD / DR / glaucoma, single centre (Second Affiliated Hospital of Zhejiang University), 573 patients reported by a benchmarking paper. Ethnicity not reported in the sources retrieved; likely a narrow pigment range. Pigment range must be measured before C is called confirmatory.
- Disease category must be adjusted for in C.

### OC5. DR HAGIS
- `M2_Vessel_seg/dataset.py` contains a 'DR-HAGIS' dataset branch. Need to confirm from the AutoMorph paper whether DR HAGIS was used for training or only for external testing before treating it as unseen. NOT yet checked.

---

## Plan and schedule (written 2026-12-05 15:37 PST)
| Date | Task |
|---|---|
| Dec 5 to 6 | Pre-registration (margins, decision rules, hypotheses H-bin and H-AV); recolouring code with mock test; RPS with frozen PCA |
| Dec 6 to 7 | 50-image pilot (8 conditions = 400 inputs, ~1.4 GPU-h at 12.3 s per input); go/no-go per pre-registered rule |
| Dec 8 to 13 | Full B (300 x 8 = 2,400 inputs, ~8.2 GPU-h), C (~840 images, ~3 GPU-h), G and A on CPU |
| Dec 14 to 20 | Manuscript |
| ~Dec 22 to 28 | Submit + preprint |

## Run index
| Run | Kaggle notebook | Version | Date | Status |
|---|---|---|---|---|
| (none yet) | | | | |
