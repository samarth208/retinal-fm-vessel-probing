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
| PC01 | pc01-pilot-gpu | v1 "v1 stage1 P0x300 + pilot 50x8" | 2026-12-05 | LAUNCHED ~16:31 PST (GPU T4 x2, internet ON, pinned environment); inputs BRSET Brazilian Multilabel Ophthalmological (dataset), brset_baseline, pb02d-v3-features-cpu-shard0..3, pb02d-v3-rel-features-cpu; status at launch: Queued. Expected ~1.5 h. |
| PC03 | pc03-fives-gpu | v1 "v1 FIVES 800 AutoMorph vs manual" | 2026-12-05 | LAUNCHED ~16:52 PST (GPU T4 x2, internet ON); input nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation (FIVES, CC BY 4.0); FAILED at cell 1 after ~12 s (AttributeError, see 17:15 entry); no GPU time lost. |
| PC03 | pc03-fives-gpu | Kaggle version 3, named "v2 FIVES 800 (gt_path fix)" | 2026-12-05 | LAUNCHED ~17:14 PST (GPU T4 x2, internet ON, same FIVES input); notebook sha256 5e1cfa091b6b4cd6; status at launch: Queued. Expected ~1.5 h. |

---

## 2026-12-05 15:49 to 16:15 PST: pre-registration, recolouring code, PC01 pilot notebook (mock-tested)

### Pre-registration (paper_c/docs/preregistration.md)
- v1 written 15:49 PST and pushed to GitHub before any recoloured image or RPS existed. Two-family hypotheses from the code reading: H-bin (binary-vessel features robust to colour/gain), H-AV (artery/vein widths sensitive to gain), H-mel (A/V family moves more under melanin). Primary targets (5): Vessel_density, Fractal_dimension, Average_width (binary family); Artery_Average_width, Vein_Average_width (A/V family). Note: this differs from the earlier draft list (vessel density, FD, mean width, arteriolar width) by adding venular width so each family has more than one target.
- Amendment 1 (15:52 PST): magnitudes set on the chromatic part of each direction (the optical melanin model mostly darkens and RPS ignores lightness); empirical condition E always included (9 conditions per image including P0); JPEG q95 4:4:4; noise pooled over the 50 pilot images; stage 1 P0 for all 300 first.
- Amendment 2 (16:13 PST): residual noise estimator; noise only inside the FOV; FOV restriction in colour stats; manipulation check (b) moved from RPS to log linear colour.

### Code
- tools/recolor.py: sRGB/linear conversion, melanin (lambda^-3.48, double pass, R:G:B relative density 0.498 : 0.722 : 1.297), lens (CVRL lenssmj template at 611/549/464 nm: 0.0202 / 0.0822 / 0.217, double pass), noise model, JPEG writer, RPS background mask and frozen PCA (re-implemented from the RPS repo), Amendment 1 calibration helpers, Amendment 2 pooled noise estimator.
- tools/make_pc01.py -> notebooks/pc01_pilot_gpu.ipynb (10 cells). Stage 1 = P0 for the 300 experiment-B images (2 chunks of 150, one per T4); calibration from original-image colour only; stage 2 = 8 conditions x 50 pilot images (5 chunks of up to 96 inputs); checks; M3 features later on CPU (PC02). AutoMorph pinned to commit 9a953e5 (asserted). M1 patched so every input is segmented (anchor line checked against the real file at that commit: found exactly once).
- Margins computed inside PC01 cell 1 from Paper B data: m_rep = SD(perturbed - original pooled over reenc/hflip/rot3)/sqrt(2); m_bio = 0.2 x between-person SD over the 2,425 originals.

### Mock tests (synthetic images only; no BRSET data)
- mock_test_recolor.py: sRGB round trip max diff 0; L* falls monotonically with melanin density; gain-only and hue-only luminance matching exact (ratio 1.000000); noise variance formula ratio 0.995 to 1.004; same seed gives the same noise field; JPEG ~0.57 s per 512 px image.
- mock_test_amend1.py: d0 for +1/+2/+3 SD gives exactly 1.0/2.0/3.0 SD chromatic shift; lens s recovers its target shift.
- mock_test_noise.py (residual estimator, 20 synthetic 600 px images, true a = 0.002, b = 1e-6): without JPEG a = 0.00194 / 0.00196 / 0.00198; with JPEG q95 a = 0.00148 / 0.00115 / 0.00102 (lower bound, as stated).
- mock_test_pc01.py runs PC01 cells 2, 4, 5, 6, 7, 8 with a stub for AutoMorph (300 synthetic 320 px images). Three runs:
  1. First run exposed (a) the old noise estimator putting variance into b (b_R = 1.7e-3), (b) noise-only N3 shifting RPS by -2.4 SD, (c) E's achieved colour change failing the RPS check.
  2. After the new estimator: E and M3 achieved log colour ~0.37 darker than intended in every channel. Cause found by debugging one image: noise had been added to the black border, so the RPS background mask (0.5th grey percentile rule) started including border pixels (bg_frac 0.55 for P0 vs 0.78 to 0.81 for noisy copies). Fixed by FOV-only noise and FOV-restricted colour stats (Amendment 2).
  3. Final run (results/mock_pc01_log.txt): all cells ok; check (b) E achieved dlog RGB [-0.2587 -0.3798 -0.6943] vs intended [-0.2573 -0.3782 -0.6969] (pass); M3 [-0.3897 -0.5651 -1.0068] vs [-0.3888 -0.5641 -1.0130] (pass); N3 pigment shift 0.003 SD (noise alone no longer moves RPS); M1 < M2 < M3 pigment shift 0.66 < 1.02 < 1.11 SD.
- Observation to check on real data (synthetic only so far): RPS is strongly lightness-dependent. Gain-only darkening (G3) moved RPS by -3.8 SD toward LESS pigmented and hue-only (H3) by +5.6 SD. CIELAB a* and b* shrink when an image is darkened, so RPS partly tracks exposure. If this holds on BRSET, it matters for experiment G and for any study that uses RPS as a pigment measure.

### Next
- Push code + amendments, then launch PC01 on Kaggle (GPU T4 x2, internet ON; inputs BRSET, brset-baseline, pb02d-v3-features-cpu-shard0..3, pb02d-v3-rel-features-cpu). Expected ~1.5 h session (700 inputs at Paper B's measured ~6.1 s wall per input with 2 GPUs, plus calibration).
- While it runs: build PC02 (CPU: AutoMorph M3 features for all PC01 inputs, then the pilot analysis per the pre-registration).

## 2026-12-05 16:31 PST: PC01 v1 launched on Kaggle
- Notebook imported from paper_c/notebooks/pc01_pilot_gpu.ipynb (31,628 B, sha256 436fadc834c83fdc, same file as on GitHub), renamed pc01-pilot-gpu: https://www.kaggle.com/code/samarthmishra208/pc01-pilot-gpu (private).
- Inputs (7): BRSET Brazilian Multilabel Ophthalmological (dataset); notebooks brset_baseline, pb02d-v3-features-cpu-shard0..3, pb02d-v3-rel-features-cpu.
- Session: GPU T4 x2, internet ON, "Pin to original environment". Kaggle GPU quota before launch: 01:57 of 45 h used this week (43 h remaining).
- Version "v1 stage1 P0x300 + pilot 50x8", Save & Run All. Status seen right after saving: Queued. Not polled further (user preference).
- Known risk: if BRSET labels.csv is not found by the glob '**/labels*.csv' (needs image_id and patient_age columns), AGE is empty and the lens magnitude falls back to s = 1 (pre-registered fallback). This will be visible in cell 1 output ("age available for ...").
- GitHub sync for this step: docs (log + preregistration with Amendments 1-2), tools (recolor.py, make_pc01.py, 4 mock tests) and notebooks/pc01_pilot_gpu.ipynb pushed 16:15 to 16:28 PST, each verified by SHA-256 in the browser. results/mock_pc01_log.txt still to push.
- Next: build PC02 (CPU): AutoMorph M3 features for every PC01 input (reuse the PB02d-v3 feature code), then the pilot analysis (deltas vs P0, margins, decision categories, M1 grade changes, timings) exactly as pre-registered.

## 2026-12-05 16:54 PST: PC03 (experiment C, FIVES) built, mock-tested, launched in the second GPU slot
- User: run in parallel (Kaggle allows 2 GPU + 5 CPU sessions per account); a friend's account can add slots. Recorded constraint: BRSET may only run on accounts of PhysioNet-credentialed users who signed the BRSET DUA; public datasets (FIVES, DR HAGIS, CHASE_DB1) can run anywhere.
- Data found on Kaggle (API search, 16:40 PST): FIVES = nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation, CC BY 4.0, train/test x Original/Ground truth, 1,602 files (800 images + 800 masks + xlsx). DR HAGIS: no clean Kaggle copy found (only small unclear uploads); not used now. Its AutoMorph-training status is still unconfirmed (OC5).
- tools/make_pc03.py -> notebooks/pc03_fives_gpu.ipynb (7 cells; sha256 7a4f4f0521f92ab7). Reuses PC01 cells 2 and 3 verbatim (recolour module, AutoMorph 9a953e5 setup with the M1 segment-everything patch). All 800 FIVES images, chunks of 100, 2 T4s, 9 h guard.
- Alignment of manual masks: AutoMorph's own fundus_prep.process_without_gb(img, label) applies the identical M0 crop and square padding to the manual mask (read from the code at 9a953e5: remove_back_area(label, bbox) then supplemental_black_area(label)).
- Per image, inside the M0 FOV: Dice, sensitivity, specificity; vessel density (vessel pixels / FOV pixels) and box-counting fractal dimension for both the AutoMorph map and the manual mask, with the same code for both. Note (deviation from pre-registration Section 7 wording, which said "the same M3 code"): density and FD here use one shared in-notebook implementation for both masks rather than AutoMorph M3, because M3 cannot be run on an external mask without rebuilding its whole folder structure. This keeps the AutoMorph-vs-manual comparison like for like; it will be stated in the Methods. Background colour (median Lab, mean linear RGB) uses the RPS mask built from the MANUAL vessel mask + AutoMorph disc, so segmentation errors cannot leak into the pigment score. RPS is applied later with the PCA frozen in PC01.
- Mock test (tools/mock_test_pc03.py, synthetic 600x700 image, AutoMorph replaced by the aligned manual mask with 10% of vessel pixels removed): shape_match 1, Dice 0.9467, sensitivity 0.8989, specificity 1.0, vd_am 0.0916 vs vd_man 0.1019, fd_am 1.4166 vs fd_man 1.4216; box_fd sanity: full square 2.0, diagonal line 1.0. All as expected.
- Bug caught before launch: FIVES train and test reuse file names, so the first version keyed ground-truth masks by file name only (test masks would have overwritten train). Fixed to key by (split, file); image ids are prefixed tr_/te_.
- Launched 16:52 PST: GPU T4 x2, internet ON, Save & Run All, status Queued. Both GPU slots on the user's account are now in use (PC01 + PC03).
- Next: PC02 (CPU, M3 features for PC01 inputs + pilot analysis), split over CPU slots.


## 2026-12-05 17:15 PST: PC03 v1 failed at cell 1; fixed and relaunched

- Failure (exact): cell 1 raised `AttributeError: 'function' object has no attribute 'notna'` on `F.gt.notna()` about 12 s into the run. Cause: a DataFrame column named `gt` is shadowed by the pandas method `DataFrame.gt`, so `F.gt` returned the method. No AutoMorph or GPU work had started.
- Fix: column renamed `gt` -> `gt_path` in make_pc03.py (cell 1 and `metrics()` now read `row.gt_path`) and in mock_test_pc03.py. No other code changed. GT lookup still keyed on (split, file).
- Mock tests rerun after the fix: metrics() on the synthetic image gave Dice 0.9467, sensitivity 0.8989, specificity 1.0 (expected about 0.95 / 0.90 / 1.0); file-listing test on a fake FIVES tree found 5 images, all with GT.
- Rebuilt notebooks/pc03_fives_gpu.ipynb, sha256 prefix 5e1cfa091b6b4cd6 (verified in the browser before import).
- Relaunched 17:14 PST in the same Kaggle notebook (Kaggle version 3, named "v2 FIVES 800 (gt_path fix)"); GPU T4 x2, internet ON, input FIVES. GPU quota at relaunch: 02:12 / 45 h used. PC01 still running in the other slot.

## 2026-12-05 17:26 PST: PC02 (pilot M3 features + pre-registered analysis, CPU) built and mock-tested; not launched yet

- Waits for PC01: it needs the PC01 output (`pc01_outputs`) attached as input, which exists only after PC01 finishes.
- notebooks/pc02_pilot_features_analysis_cpu.ipynb (sha256 prefix c3e7101e9088f3e3), built by tools/make_pc02.py. 5 cells.
  - M3: PB02d cells copied verbatim (rebuild `*_process` masks from `resize_binary` and `artery_vein/resized`, AutoMorph `optic_disc_centre()`, unmodified M3 scripts). Checked that PC01's save_chunk keeps everything this needs: M0/crop_info.csv, M1 csv, all M2 folders except uncertainty and binary_vessel raw/resize.
  - Runs over s1_chunk00..01 (P0 x 300) and s2_chunk00..04 (8 conditions x 50) = 700 inputs. Expected about 7 s per input on 4 CPUs (Paper B), so about 80 min.
  - Analysis follows Sections 6 and 10 and Amendments 1-2. Implementation choices fixed now, before any feature exists: (1) values outside the plausibility bounds used for the margins (median +- 5 robust SD over the 2,425 originals) are set to missing for every condition; an unbounded sensitivity analysis is also printed; (2) two-sided bootstrap p = 2 x min(share of resampled means <= 0, share >= 0), Holm on these across the 5 primary targets per contrast; (3) ICC(2,1) absolute agreement for ICC(P0, c); (4) dose response = slope of delta on the step number 1, 2, 3 (chromatic SD steps of Amendment 1); (5) secondary targets are labelled "sensitive (unadjusted)" when p_boot < 0.05 and |delta| > margin.
- Mock test (tools/mock_test_pc02.py, output in results/mock_pc02_log.txt): synthetic features, 300 images in 150 patients, known effects (A/V widths +3 m_rep under G3 and M3, nothing else). All 5 classification checks gave the expected class; H-bin True, H-AV True, H-mel 2.487 [2.381, 2.592] supported; the one implausible value was removed by the bounds (unbounded H-mel collapses, as expected); GPU s/input computed from status.csv.
- Pre-registration Amendment 3 written for these analysis details (items 1-5 above) before any M3 feature exists; pushed with this entry.
