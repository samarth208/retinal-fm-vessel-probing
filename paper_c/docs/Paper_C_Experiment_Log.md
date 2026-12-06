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
- GitHub sync (17:37 PST): preregistration.md (sha d884b6e86728dd61), this log, tools/make_pc02.py, tools/mock_test_pc02.py, results/mock_pc02_log.txt pushed and verified by SHA-256 from GitHub raw. Also verified: PC03 v2 notebook (5e1cfa091b6b4cd6) and make_pc03.py on GitHub. notebooks/pc02_pilot_features_analysis_cpu.ipynb not yet pushed (browser transfer failed its hash check); it is rebuilt exactly by tools/make_pc02.py and will be pushed when PC02 launches.

## 2026-12-05 18:52 PST: PC01 v1 finished (pilot, GPU T4 x2, 1.80 session h). Exact output: results/pc01_v1/pc01_v1_log_clean.txt (all 203 log lines, as pasted by the user)

Technical pilot criteria (pre-registration Section 6, Amendments 1-2):
- (1) replaced by checks (a)/(b): (a) M3 pigment shift +1.923 SD of P0 RPS (reported only); E RPS shift 24.84 vs tertile difference 26.49. (b) E achieved dlog RGB [-0.7324 -0.3183 0.6766] vs intended [-0.7324 -0.3186 0.6757] -> True; M3 [-1.8702 -2.7213 -4.4563] vs [-1.8773 -2.7242 -4.8918] -> True (blue just inside 10%).
- (2) segmentation outputs: skeletons 400, A/V process 400 of 400 -> True.
- (3) GPU 17.59 s per input per GPU (Paper B 12.3; limit 18.45) -> True, but 43% slower than Paper B. Wall time 8.79 s per input with 2 GPUs. Full B (2,000 inputs) = 4.89 h in one T4 x2 session, or 2.44 h per slot if split.
- All three technical criteria pass.

Calibration (calibration.json): RPS PCA components [-0.6601, -0.7512] / [0.7512, -0.6601], mean (a*, b*) [32.25, 48.57], EVR [0.750, 0.250], pig_sign +1, RPS SD 12.18. RPS by tertile L* 56.13 / 50.14 / 44.03; corr(RPS, L*) = -0.483. Chromatic melanin projection SD 0.733; d0 M1/M2/M3 = 0.273/0.546/0.819. Lens shift 0.526 -> s = 0.803 (Canon only: 48 old / 30 young; Nikon 0 old / 2 young; age available for 181 of 300). E log T [-0.732, -0.319, +0.676]. Noise a = [2.0e-6, 3.2e-6, 3.1e-6], b = [1.4e-6, 1e-7, 0]. M3 luminance gain median 0.113 (range 0.095-0.128).
Manipulation table (median over 50 pilot images): dpig SD / dL* / drps: M1 +0.46 / -14.3 / +5.6; M2 +1.13 / -25.4 / +13.8; M3 +1.92 / -34.0 / +23.4; LY -0.31 / -3.6 / -3.8; G3 +2.66 / -34.2 / +32.4; H3 -1.65 / +0.28 / -20.1 (clip 0.026); N3 0.0001 / 0 / 0.0006; E +2.04 / -10.8 / +24.8.
M1 grades (0/1; no grade 2 anywhere): P0 (all 300) 237/63; pilot conditions E 38/12, G3 46/4, H3 30/20, LY 41/9, M1 41/9, M2 39/11, M3 29/21, N3 41/9.

Scientific problems found in the pilot (colour statistics only; no M3 feature of any Paper C image exists yet):
1. The optical melanin direction is the opposite of the real one in BRSET. cos(E, melanin) in chromaticity = -0.9999. Unit chroma directions: melanin model [+0.585, +0.201, -0.786] (less blue relative to red), observed high-minus-low RPS tertile [-0.593, -0.189, +0.782] (less red relative to blue). Likely reason: RPE/choroidal melanin lies behind the neural retina, so it mainly removes the deep red reflectance; a uniform double-pass absorber (my Beer-Lambert model) gets the colour direction wrong. M1-M3 therefore do not represent natural pigmentation.
2. M3 magnitude is far outside the observed range: L* -34 (the whole low-to-high RPS tertile difference is 12.1 L*), luminance x0.11, blue transmittance 0.0075. Even M1 (-14.3 L*) exceeds the tertile range.
3. RPS mostly tracks lightness in this setting: gain-only darkening (G3, no hue change) moves RPS +2.66 SD, more than M3; hue-only M3 (H3) moves it -1.65 SD. CIELAB a*, b* shrink with L*, so RPS is not chromaticity-only.
4. The noise model adds almost nothing (fitted a ~3e-6, b ~0; N3 changes nothing measurable). JPEG smoothing of the originals hides sensor noise, so the darker-capture noise is not reproduced. Stated limitation; N3 is close to a null control.
Decision pending (user): the pre-registration pilot rule says continue if the technical criteria pass and nothing changes; I recommend an amendment before the full run (see chat 18:55 PST). Also pending: PhysioNet answer on BRSET processing on Kaggle; no new BRSET notebook is launched until the user decides.

## 2026-12-05 19:08 PST: user decision and Amendment 4; PC04 (full B) built and mock-tested

- User: "physionet is fine" (BRSET processing on Kaggle cleared by the user; keep the written confirmation with the project records).
- Pre-registration Amendment 4 written (conditions E05/E10/E15/EG/EH/NE/LY/MR for all 300 images; contrasts K1-K4 on E; pilot reported separately; G uses L* and the E projection; experiment-C and reporting additions from the field-norms review). Written before any M3 feature exists.
- tools/make_pc04.py builds notebooks/pc04_fullB_shard0_gpu.ipynb and pc04_fullB_shard1_gpu.ipynb (150 images x 8 conditions = 1,200 inputs each; 13 chunks of 96). Inputs: BRSET + PC01 output. Reuses PC01 cells 2, 3, 4, 9 verbatim; calibration from PC01 calibration.json; P0 masks from PC01 s1_chunk00/01. Expected 1,200 x 8.79 s = 2.9 h per shard (PC01 speed).
- Mock test (tools/mock_test_pc04.py, results/mock_pc04_log.txt; synthetic images, AutoMorph stub): all cells run; check (b) True for E05/E10/E15; 1,200/1,200 outputs; MR d0 found by bisection (synthetic target 0.636 matched). One bug found and fixed before launch: M1 crosstab on a concatenation with duplicate index (cell 7) -> ignore_index.
- PC04 shard 0 launched 19:12 PST as Kaggle notebook pc04-fullB-shard0-gpu, version "v1 full B shard0 (Amendment 4)"; notebook sha256 prefix da958053888e4e06 (verified in the browser before import, chunked transfer); inputs BRSET + pc01-pilot-gpu output; GPU T4 x2, internet ON; quota 05:16 / 45 h at launch. Shard 1 waits for the second GPU slot (PC03 still running).
- PC02 launched 19:15 PST as Kaggle notebook pc02-pilot-features-analysis-cpu, version "v1 pilot M3 features + analysis" (CPU, internet ON); notebook sha256 prefix c3e7101e9088f3e3 (verified in browser); input pc01-pilot-gpu output. At the same time the Kaggle activity list showed PC03 (pc03-fives-gpu) as Successful.
- PC04 shard 1 launched 19:19 PST as Kaggle notebook pc04-fullB-shard1-gpu, version "v1 full B shard1 (Amendment 4)"; notebook sha256 prefix f02c9719a414be88 (verified in browser); inputs BRSET + pc01-pilot-gpu output; GPU T4 x2, internet ON; quota 05:18 / 45 h.

## 2026-12-05 19:22 PST: PC03 (experiment C, FIVES) finished, Kaggle version 3. Exact output: results/pc03_v3/pc03_v3_log_clean.txt (all 75 lines)

- 800 images (train 600, test 200; 200 per category A/D/G/N), all with manual GT; 8 chunks of 100, rc 0, 800 metric rows, 0 errors; 1.53 session h; 13.27 GPU s per image per GPU. shape_match all True.
- Overall (n = 799 Dice / 798 sensitivity / 799 specificity; one row missing Dice and two missing sensitivity, min Dice 0.000, to be inspected): Dice mean 0.7979 (SD 0.1463, median 0.8474), sensitivity 0.6956 (median 0.7480), specificity 0.9980.
- By category (mean): Dice A 0.837, D 0.763, G 0.728, N 0.864; sensitivity A 0.741, D 0.644, G 0.618, N 0.779; vessel density AutoMorph vs manual A 0.0757/0.0973, D 0.0629/0.0908, G 0.0602/0.0870, N 0.0920/0.1148; box-counting FD AutoMorph vs manual A 1.424/1.476, D 1.373/1.452, G 1.353/1.457, N 1.449/1.495. AutoMorph under-segments relative to the manual reference in every category.
- Background colour (manual-vessel RPS mask): L* mean A 36.3, D 28.8, G 18.7, N 23.8 (overall range 5.0-66.6); a* range 3.3-52.1; b* range 2.5-57.0. Frozen BRSET RPS of the category-mean (a*, b*): A 11.95, D 16.22, G 30.68, N 24.83 (BRSET P0: mean 0, SD 12.18). FIVES images are much darker than BRSET, and appearance is strongly confounded with disease category (the darkest category, glaucoma, has the lowest Dice and sensitivity). The pre-registered adjustment for category is essential; the confirmatory check (FIVES RPS SD >= 0.5 x 12.18) needs the per-image values (PC07).
- M1 grades: 453 good, 184 usable, 163 reject (20%).
- Not yet done (pre-registration Section 7 and Amendment 4 item 5): feature error from AutoMorph's own M3 code on the AutoMorph map and on the manual mask (PC03 used one box-counting implementation for both); Bland-Altman; precision/IoU; regressions on RPS, L* and the E projection with category adjustment.

## 2026-12-05 21:01 PST: PC02 v1 finished (CPU, 99.1 min). Exact output: results/pc02_v1/pc02_v1_log_clean.txt (all 276 lines; SHA-256 of the saved file equals the browser copy, 61d7057d5b952801)

- M3 on all 700 PC01 inputs: 7 chunks, rc [0,0,0] for every chunk, vessel density non-missing for 700/700; 5.3-7.9 s per input (M3 step).
- Pilot sample: 50 images from 50 patients (no clustering in the pilot). Plausibility bounds set to missing: VD 0, FD 13, mean width 17, arteriolar width 13, venular width 18 values (all conditions together).
- These are the pre-Amendment-4 pilot conditions; per Amendment 4 they are reported separately and descriptively. Primary (bounded) results, mean delta [95% CI] vs m_rep:
  - E (empirical pigment direction, = E10 of the full run): VD -0.00027 [-0.00046, -0.00008] robust; FD -0.0012 robust; mean width +0.05 robust; arteriolar width -2.79 [-3.66, -1.88] px sensitive (-0.20 between-person SD); venular width -5.23 [-6.14, -4.39] px sensitive (-0.35 SD). Secondary: arteriolar FD -0.0083, venular FD -0.0155, CRAE -13.6 (n 10), CRVE -16.4 (n 11), all sensitive (unadjusted). Tortuosity robust.
  - G3 (gain only, luminance x0.11): VD -0.0040 (2.7 x m_rep) and FD -0.0125 sensitive; arteriolar -18.5, venular -26.3 px sensitive (-1.4 / -1.8 SD); mean width inconclusive.
  - H3 (hue only, M3 hue): VD -0.0054, FD -0.0139, mean width -2.67 sensitive; arteriolar -4.4, venular -3.7 px sensitive.
  - N3 (noise only): every target robust (noise model near zero, as expected).
  - LY: binary family robust; arteriolar -2.65, venular -2.86 px sensitive (just above m_rep, inconclusive vs m_bio).
  - M3: VD -0.021, FD -0.068, arteriolar -21.9, venular -21.6 px (all about -1.5 to -1.7 SD); A/V FD missing for many copies (n 36 and 24 of 50). Dose response M1-M3 per SD step: VD -0.0095, FD -0.031, arteriolar -6.6, venular -5.8 px.
  - Hypotheses on the pilot conditions: H-bin False (binary targets not robust to G3/H3 darkening/hue at these extreme magnitudes); H-AV True; H-mel -2.807 [-4.602, -0.854] False (in m_rep units the binary family moved more, because VD repeatability is very tight, m_rep 0.0015; in between-person SD units both families moved about -1.5 to -1.7 SD under M3).
  - Unbounded sensitivity analysis: same classifications for all primary targets except K2 mean width and minor n changes; H-mel -2.701 [-4.666, -0.534].
- AutoMorph M1 grade changed vs P0: M1 2%, M2 10%, M3 26%, LY 2%, G3 8%, H3 24%, N3 2%, E 16% (grader is sensitive to hue, little to gain, consistent with its per-image normalisation). No reject grades in the pilot.
- Interpretation (pilot, n = 50): at realistic magnitude (E), the binary-vessel measurements are robust, but artery/vein widths fall by 0.2-0.35 between-person SD, outside the repeatability margin. This is the pattern H-AV predicts and is what the full run (PC04, E05/E10/E15 with matched controls, 300 images) tests confirmatorily.

## 2026-12-05 21:03 PST: PC05 (full-B M3 features, 4 CPU shards) and PC06 (full-B analysis) built; PC06 mock-tested

- tools/make_pc05_pc06.py builds notebooks/pc05_fullB_features_shard0..3_cpu.ipynb (PC02 M3 cells, chunks f0/f1_chunk00..12 from both PC04 outputs, assigned by sorted position modulo 4; about 6-7 chunks of 96 = about 600 inputs per shard, expected about 1.4 h each at the PC02 speed of 8.5 s per input) and notebooks/pc06_fullB_analysis_cpu.ipynb (PC02 analysis code with the Amendment-4 contrasts, 90% CIs/TOST flag, per-condition missing counts, H-pig also in between-person SD units, end-to-end analysis excluding reject-graded copies; P0 features from PC02).
- Notebook sha256 prefixes: pc05 shard0 e0b8f6770cf07fe6, shard1 23d46ff157f942d7, shard2 494dc83af5742a88, shard3 aafcf0a49a143827; pc06 3998ae3c343913c3.
- Mock test of PC06 (tools/mock_test_pc06.py, results/mock_pc06_log.txt; synthetic features with A/V widths +1/+2/+3 m_rep x 1.5 under E05/E10/E15 and +4.5 m_rep under EG, nothing else; some reject grades): all 5 classification checks as expected; H-bin True, H-AV True, H-pig 2.703 [2.672, 2.733]; dose-response slopes recovered (A/V about 1.5 m_rep per step, binary about 0); QC analysis file written.
- PC05 launches when both PC04 shards finish (needs their outputs as inputs).

## 2026-12-06 08:39 PST: PC04 shards 0 and 1 finished (full experiment B under Amendment 4). Exact outputs: results/pc04_v1/pc04_shard0_v1_log_clean.txt (SHA-256 a69f96516bc4ba2b... matches the Kaggle page) and pc04_shard1_v1_log_clean.txt (577dcf3dde887479..., matches)

- Shard 0: 150 images (Canon 92, Nikon 58), 13 chunks, all rc 0, 1,200/1,200 skeletons and A/V outputs, 2.89 session h, 16.59 GPU s per input per GPU. Shard 1: 150 images (Canon 84, Nikon 66), all rc 0, 1,200/1,200, 3.15 h, 18.13 s.
- MR d0 = 0.18335, T [0.6569, 0.5434, 0.3345], luminance factor 0.6031 (target 0.6031).
- Manipulation (median over 150; shard 0 / shard 1): dRPS (SD) E05 1.02/1.03, E10 2.00/2.02, E15 2.94/2.95, EG 0.73/0.77, EH 1.50/1.47, NE 0.00/0.00, LY -0.31/-0.29, MR 0.28/0.33; dL* E05 -5.5/-5.7, E10 -10.4/-10.7 (observed tertile difference -12.1), E15 -14.5/-15.0, EG -10.1/-10.4, EH -0.31/-0.30, LY -3.6/-3.6, MR -10.0/-9.9. Check (b) True for E05/E10/E15 in both shards. Clipping: median 0 everywhere; max 0.0084/0.0114 (E15), 0.0136/0.0190 (EH), 0.136/0.135 (NE, the black-border noise edge).
- M1 grades (0/1/2), shard 0 + shard 1: E05 230/70/0, E10 211/89/0, E15 176/122/2, EG 241/59/0, EH 206/94/0, LY 238/62/0, MR 240/60/0, NE 237/63/0 (P0: 237/63/0).
- Next: PC05 (M3 for the 2,400 copies, 4 CPU shards), then PC06.
- PC05 shards 0-3 launched by 08:44 PST as Kaggle notebooks pc05-fullB-features-shard0..3-cpu (version "v1 M3 full B shardK"); notebooks verified in the browser by SHA-256 (e0b8f6770cf07fe6, 23d46ff157f942d7, 494dc83af5742a88, aafcf0a49a143827); inputs pc04-fullB-shard0-gpu and pc04-fullB-shard1-gpu outputs; CPU, internet ON.
- GitHub sync (08:55 PST): pushed and checked by SHA-256 in the browser: results/pc01_v1, pc02_v1, pc03_v3, pc04_v1 exact logs; tools/make_pc04.py, mock_test_pc04.py, make_pc05_pc06.py, mock_test_pc06.py; this log. Not pushed (regenerable): notebooks/pc02, pc04 x2, pc05 x4, pc06 (built exactly by the tools above; SHA-256 prefixes in this log) and the mock-test output files.

## 2026-12-06 09:09 PST: PC07 (experiment G inputs: background colour of all 2,425 BRSET analysis originals, CPU) built, mock-tested and launched

- Reason: Paper B's PB02v3 run saved the AutoMorph vessel (raw_binary) and optic disc (optic_disc_cup/raw) masks for every original, and the M0 crop is recomputed on CPU with AutoMorph's own fundus_prep.process_without_gb (PC03 showed it reproduces the M0 geometry exactly), so experiment G needs no GPU segmentation.
- tools/make_pc07.py builds notebooks/pc07_g_colour_cpu.ipynb (sha256 1f17872b86731e94): PC01 cell 1 (analysis set, margins; OUT pc07_outputs) and cell 2 (recolour module) verbatim; cell 3 computes per-image median CIE Lab, mean linear RGB and background fraction (same background mask rule as PC01), the frozen PC01 RPS and the chromatic projection on the E direction (log background colour, mean removed), with 4 worker processes. Per-image table g_colour.csv stays on Kaggle; only aggregates are printed. Validation: the 300 experiment-B images are compared with their PC01 P0 colour statistics (median absolute difference, Pearson r).
- Mock test (tools/mock_test_pc07.py, results/mock_pc07_log.txt): 40 synthetic images, 0 errors.
- Launched 09:09 PST as Kaggle notebook pc07-g-colour-cpu (Copy & Edit of pc01-pilot-gpu to inherit its inputs; notebook replaced by import, verified in the browser by SHA-256 1f17872b86731e94), version "v1 G colour stats". Inputs: BRSET, brset_baseline, pb02d-v3-features-cpu-shard0..3, pb02d-v3-rel-features-cpu, pb02v3-segmentation-full-save-gpu output, pc01-pilot-gpu output. Accelerator None, internet ON. Runs in parallel with PC05.

## 2026-12-06 10:30 PST: PC07 finished (experiment G colour statistics). Exact output: results/pc07_v1/pc07_v1_log_clean.txt (SHA-256 5146e4e4feea2bc8..., 57 lines, matches the Kaggle log page)

- Successfully ran in 3,675 s (CPU, 4 workers; colour step 56.3 min). Analysis set 2,425 (= Paper B); margins identical to PC01. raw_binary masks found for 2,426 images, all 2,425 analysis originals covered; 2,425 colour rows, 0 errors; no mask needed resizing; median background fraction 0.405.
- Validation against PC01 P0 (300 experiment-B images, independently re-encoded and segmented): median absolute difference L* 0.0072, a* 0.0082, b* 0.0083, linear RGB <= 0.0002; Pearson r 1.0 for all six. The CPU-recomputed M0 crop with the PB02v3 masks reproduces the experiment-B colour measurement.
- All originals: L* mean 48.66 (SD 10.36); RPS mean 0.08 (SD 11.66; PC01 calibration SD 12.18); proj_E mean -2.504 (SD 0.751).
- By camera (mean, SD): Canon CR L* 44.92 (8.54), RPS -0.71 (11.57), proj_E -2.728 (0.737); Nikon NF5050 L* 56.60 (9.37), RPS 1.73 (11.71), proj_E -2.030 (0.527). Camera shifts background lightness by about 1.1 SD and proj_E by about 0.9 SD, so every G model adjusts for camera.
- Spearman correlations: L* vs RPS -0.468, L* vs proj_E 0.105, RPS vs proj_E 0.662; age vs L* 0.400, vs RPS -0.375, vs proj_E -0.303 (age available for part of the sample only). Appearance varies with age, which is the route by which a colour sensitivity could bias age associations.

## 2026-12-06 10:30 PST: PC08 (experiment G analysis, CPU) built and mock-tested; launches after PC06

- tools/make_pc08.py builds notebooks/pc08_g_analysis_cpu.ipynb (sha256 4796996e11a83177): PC07 cell 1 verbatim (OUT pc08_outputs) and a G cell implementing Section 8 with Amendment 4 item 4. Operational details fixed here, before any recoloured-copy feature (PC05/PC06) is seen: (1) sensitivity model per primary target = OLS of delta (copy minus P0, bounded as in the primary B analysis) on [1, dL*, dproj_E] over E05, E10, E15, EG, EH, LY, MR and NE (NE is the noise-only reference that anchors the intercept); dL* and dproj_E are measured on the same P0 background pixels (PC04 colour_stats vs PC01 P0); (2) bias per original = b_L x (L* - median) + b_P x (proj_E - median); (3) association model: target on age per 10 y, female (patient_sex 2), diabetes, any DR (diabetic_retinopathy, else DR_ICDR > 0), hypertension (pre-registered rule on comorbidities), camera Nikon; complete cases; a covariate with one level is dropped and reported; (4) one patient-clustered bootstrap (2,000, seed 11) over the 2,425 originals, re-estimating the sensitivities in every replicate from the B images of the resampled patients, gives CIs for raw and corrected coefficients and for their difference; (5) tertile comparison by RPS (pre-registered) and by L* (secondary): observed high-minus-low difference and the part predicted by the bias; (6) supporting analysis A (descriptive, 1,000 replicates): target on RPS, L* or proj_E per SD, adjusted for age, sex, diabetes, camera. Also printed: observed vs predicted mean delta per condition (model fit), R^2, share of originals inside the experimental appearance range. Outputs g_sensitivity, g_associations, g_tertiles, g_support_A (aggregates).
- Mock test (tools/mock_test_pc08.py, results/mock_pc08_log.txt; known answer: A/V width delta = 0.3 dL* + 2.0 dproj_E, binary insensitive, originals' width = age effect 1.0 per 10 y + the same colour bias, L* correlated with age): recovered b_L 0.300/0.305, b_P 1.987/1.998, binary b_L about 0; age coefficient for A/V widths 1.93 raw -> 0.97/0.96 corrected (truth 1.0), binary targets unchanged.
- Inputs at launch: as PC07 plus pc04-fullB-shard0/1-gpu, pc06 and pc07-g-colour-cpu outputs.

## 2026-12-06 11:25 PST: PC05 shards 0-3 finished (M3 features for all 2,400 recoloured copies). Exact outputs: results/pc05_v1/pc05_shard0..3_v1_log_clean.txt (SHA-256 b9da9b3a2ad6bb4a, d6d56449a0bfb380, 3fcf164e9d575d8c, 8c9ed15a4b95a918; each matches its Kaggle log page)

- Run times: shard 0 9,048 s (7 chunks, M3 150.3 min), shard 1 7,465 s (7 chunks, 124.0 min), shard 2 6,936 s (6 chunks, 115.1 min), shard 3 6,316 s (6 chunks, 104.9 min). Shard 0 was slowest because it had 7 chunks and M3 ran about 13-15 s per input in its chunks (vs 8.5 s per input assumed from PC02).
- All 26 chunks: return codes [0, 0, 0]; skeletons 2,400, macular process 2,400, feature rows 2,400, vessel density non-missing 2,400 of 2,400.
- PC06 (notebook sha256 3998ae3c343913c3, verified in the browser before import) launched 11:24 PST as Kaggle notebook pc06-fullB-analysis-cpu, version "v1 full B analysis". Inputs: pc01-pilot-gpu, pc02-pilot-features-analysis-cpu, pc05-fullB-features-shard0..3-cpu outputs. Accelerator None, internet ON. PC08 follows when PC06 has finished (it needs the PC06 output).

## 2026-12-06 11:38 PST: PC06 finished (full experiment B, 300 images x 8 conditions, Amendment 4 contrasts). Exact output: results/pc06_v1/pc06_v1_log_clean.txt (SHA-256 0696f9f1c1798979..., 379 lines, matches the Kaggle log page)

- Ran in 47.2 s. 2,700 feature rows (P0 300 from PC02 + 8 x 300 from PC05). The heading text "pilot images" is inherited from the PC02 code; the analysis is on all 300 images (300 patients). Values set to missing by the pre-registered plausibility bounds (all conditions): VD 0, FD 18, mean width 48, arteriolar width 36, venular width 43.
- Primary classification (m_rep, Holm within contrast; mean delta [95% CI], delta in between-person SD):
  - K1 pigmentation E10: VD -0.00040 [-0.00051, -0.00031] robust; FD -0.0019 robust; mean width +0.12 px robust; arteriolar width -2.99 px [-3.38, -2.64] (-0.22 SD) sensitive; venular width -4.72 px [-5.13, -4.27] (-0.32 SD) sensitive. ICC(P0, E10): 0.997, 0.996, 0.997, 0.916, 0.901.
  - K2 gain only EG: binary targets robust (VD -0.00089, FD -0.0027, mean width -0.31 px); arteriolar -5.06 px (-0.37 SD), venular -5.85 px (-0.39 SD) sensitive.
  - K3 hue only EH: binary targets robust; arteriolar +2.99 px (+0.22 SD) sensitive; venular +2.79 px (+0.19 SD) sensitive (inconclusive vs m_bio). Hue alone at matched luminance widens A/V; darkening narrows them.
  - K4 noise only NE: all 11 targets robust (A/V +0.04 / -0.02 px).
  - LY: binary robust; arteriolar -2.72 px sensitive, venular -2.76 px inconclusive. MR (theory melanin model, darkening matched to E10): binary VD/FD inconclusive (-0.0014, -0.0035; robust vs m_bio), mean width robust; arteriolar -6.03 px (-0.44 SD), venular -6.31 px (-0.43 SD) sensitive.
  - Dose response E05/E10/E15: A/V widths E05 -1.22/-2.16 px (robust), E10 -2.99/-4.72 (sensitive), E15 -4.04/-6.90 (sensitive); slope per 0.5x step arteriolar -1.41 px (-0.56 m_rep), venular -2.37 px (-0.86 m_rep); binary slopes about 0.
  - Secondary (unadjusted): arteriolar FD -0.010 and venular FD -0.021 (-0.21/-0.48 SD) sensitive under E10; CRAE -11.0 and CRVE -16.8 (about -0.21 SD) sensitive under E10 but only about 65 of 300 images have CRAE/CRVE; tortuosity robust under all contrasts.
- Hypotheses: H-bin True; H-AV True; H-pig 1.139 [1.030, 1.236] supported (between-person SD units 0.250 [0.231, 0.267]). Same conclusions in the unbounded sensitivity analysis (H-pig 1.144 [1.028, 1.257]) and in the end-to-end analysis excluding reject-graded copies (2 copies, both E15).
- M1 grades (0/1/2): P0 237/63/0; E05 230/70/0; E10 211/89/0; E15 176/122/2; EG 241/59/0; EH 206/94/0; NE 237/63/0; LY 238/62/0; MR 240/60/0. Grade changed vs P0: E05 5.7%, E10 12.7%, E15 24.3%, EG 1.3%, EH 13.7%, NE 0.7%, LY 4.3%, MR 3.7%.
- Reading: at the realistic pigmentation-associated colour difference (E10, one observed high-minus-low RPS tertile), AutoMorph's binary-vessel biomarkers are equivalent within repeatability, while artery/vein widths fall by about 0.2-0.3 between-person SD. Darkening (gain) narrows A/V widths and the E hue widens them, so the net E10 effect is smaller than the gain-only effect.

## 2026-12-06 11:37 PST: PC08 (experiment G analysis) launched

- Kaggle notebook pc08-g-analysis-cpu (Copy & Edit of pc07-g-colour-cpu to inherit its inputs; notebook replaced by import, verified in the browser by SHA-256 4796996e11a83177), version "v1 G analysis". Added inputs: pc04-fullB-shard0-gpu, pc04-fullB-shard1-gpu, pc06-fullB-analysis-cpu, pc07-g-colour-cpu outputs. Accelerator None, internet ON.

## 2026-12-06 11:52 PST: PC08 finished (experiment G). Exact output: results/pc08_v1/pc08_v1_log_clean.txt (SHA-256 af803b768661fc4d..., 164 lines, matches the Kaggle log page)

- Ran in 404.8 s. 2,400 copies with colour stats; sensitivity rows non-missing: VD 2,400, FD 2,383, mean width 2,357, arteriolar 2,360, venular 2,360. Originals with colour 2,425 of 2,425. Covariates: female 1,469 / male 956; diabetes yes 386; any DR 147; comorbidities empty for 1,213, so hypertension coded 1 = 480, 0 = 732, missing 1,213; complete-case originals 1,212 of 2,425. Nikon share by RPS tertile 0.271/0.303/0.388, by L* tertile 0.104/0.214/0.645.
- G1 sensitivity model (per unit; 95% CI): arteriolar width b_L 0.492 [0.464, 0.520] px per L*, b_P 2.24 [1.95, 2.54] px per proj_E unit, R^2 0.40; venular b_L 0.630 [0.599, 0.662], b_P 1.53 [1.21, 1.86], R^2 0.44. Condition means reproduced within 0.28 (arteriolar) and 0.33 (venular) m_rep. Binary targets: coefficients near 0 (bias SD 0.03-0.04 between-person SD). Implied bias SD across the 2,425 originals: arteriolar 0.40, venular 0.45 between-person SD. 92.4% of originals have |L* - median| within the largest experimental |dL*|, 96.7% for proj_E. Note: experiment B only darkened (dL* <= 0); applying the model to originals lighter than the median extrapolates the sign.
- G2 associations (complete cases; raw -> corrected; change [95% CI]):
  - Binary targets: every change < 3.1% of the raw coefficient except camera (VD -25%, FD -7.6%, mean width -15%; all camera coefficients have CIs including 0). No conclusion changes.
  - Arteriolar width: age +1.59 [0.72, 2.45] -> +0.85 [-0.01, 1.69] px per 10 y (change -0.74 [-0.89, -0.58], -47%); Nikon +6.72 [1.93, 11.65] -> +1.46 [-4.19, 6.83] (-5.26 [-7.57, -3.06], -78%); diabetes -6.98 -> -6.30 (+0.68 [0.16, 1.17], -10%; CI still excludes 0); female, any DR, hypertension: no conclusion change.
  - Venular width: age +1.27 [0.37, 2.20] -> +0.16 [-0.70, 1.03] (-1.10 [-1.31, -0.90], -87%); Nikon +5.44 -> -0.76 (-6.19 [-8.99, -3.61]); female +2.32 [0.31, 4.33] -> +1.85 [-0.23, 3.84] (change -0.47 [-1.06, 0.11]); diabetes -3.49 -> -2.69 (+0.80 [0.09, 1.42]).
  - Conclusion changes (CI excludes 0 raw but not corrected): arteriolar age, arteriolar camera, venular age, venular sex.
- G3 tertiles (high minus low; observed vs predicted by the bias): RPS (pre-registered): VD +0.0029 [0.0016, 0.0041] (0.23 SD) vs predicted +0.0002; FD +0.0061 (0.15 SD) vs -0.0001; arteriolar +1.16 [-0.47, 2.61] vs -2.69 [-3.31, -2.04]; venular -0.82 [-2.40, 0.75] vs -4.73 [-5.50, -3.95]. L* (secondary): arteriolar +1.71 [0.20, 3.25] vs predicted +11.32; venular +2.55 [0.95, 4.00] vs +14.25.
- Supporting A (per between-image SD of the appearance variable, adjusted for age, sex, diabetes, camera): arteriolar width on L* +0.22 [-0.83, 1.24] px, venular +1.28 [0.11, 2.47] px; on proj_E +2.61 and +2.84 px; on RPS -1.50 and -2.07 px. VD and FD on L* +0.0027 and +0.0063 (0.22 and 0.16 SD).
- Consistency check (computed from the logged coefficients): the experimental sensitivity predicts 5.10 (arteriolar) and 6.52 (venular) px per SD of L*, but the observed adjusted cross-sectional slope is 0.22 and 1.28 px per SD (4% and 20% of the prediction); for proj_E the prediction is 1.68 and 1.15 px per SD vs observed 2.61 and 2.84. The L* tertile comparison shows the same gap (predicted +11.3/+14.3 px, observed +1.7/+2.6 px). So the lightness sensitivity measured under a global synthetic transmittance change does not transfer at full strength to natural between-image lightness differences (or is offset by something correlated with lightness). The pre-registered corrected coefficients (G2) assume full transfer and are therefore upper bounds on the colour bias in these associations, mainly through lightness. This must be stated in the paper; the binary-family conclusion (no meaningful bias) does not depend on it.

## 2026-12-06 12:04 PST: POST HOC plan for experiment G (PC09: transfer-adjusted sensitivity analysis), fixed before it is run

- Motivation: the PC08 transfer check (lightness sensitivity over-predicts the natural cross-sectional lightness association by 5-25x). The pre-registered full-transfer estimates (PC08) are kept unchanged and reported as pre-registered; everything below is post hoc and will be labelled so. Terminology for the paper: "full-transfer scenario", "hue-only scenario", "empirically informed partial-transfer scenario", "bias-adjusted sensitivity estimate" (not "upper/lower bound" or "true corrected association").
- Model: Y_adj(lambda) = Y - B_hue - lambda x B_light, with B_hue = b_P (proj_E - median) and B_light = b_L (L* - median); b_L and b_P re-estimated in every bootstrap replicate exactly as in PC08 (same seed 11, same 2,000 patient resamples), so lambda = 1 must reproduce PC08's corrected coefficients (built-in check). The hue correction is kept at full strength in every corrected scenario (observed adjusted proj_E associations were at least as large as the experimental prediction).
- Because the association model is OLS on the same complete cases, beta(lambda) = beta(Y) - beta(B_hue) - lambda x beta(B_light) is exactly linear and therefore monotone in lambda; each scenario gets a CI for the coefficient and a paired CI for its change from the uncorrected coefficient.
- Scenarios: no correction; hue only (lambda 0); partial transfer 0.04, 0.10, 0.20; full transfer (lambda 1, pre-registered); a grid 0 to 1 by 0.01 (csv, for the figure); and a biomarker-specific empirical lambda re-estimated in every replicate as (coefficient of L* - median in OLS of Y on L* - median, proj_E - median, age, sex, diabetes, camera) / b_L, clipped to [0, 1], so its uncertainty propagates. The empirical lambda treats the whole adjusted cross-sectional lightness association as artefact; that assumption will be stated. Lambda is only interpretable for targets with a non-zero lightness sensitivity (the A/V widths); for the binary targets b_L is near 0 and the ratio is unstable.
- Same scenarios applied to the tertile comparisons (RPS pre-registered grouping, L* secondary).
- tools/make_pc09.py builds notebooks/pc09_g_transfer_cpu.ipynb (sha256 86a047dcef043708; PC08 cell 1 and PC08 setup code verbatim, new analysis code). Mock test (tools/mock_test_pc09.py, results/mock_pc09_log.txt; synthetic world with full transfer): empirical lambda 0.970 / 0.998 for A/V widths; age coefficient 1.93 raw -> 0.97 / 0.96 at full transfer and 0.99 / 0.96 at the empirical lambda (truth 1.0); grid lambda = 1 equals the full-transfer row; second differences of beta over the lambda grid 2e-16 (linear).
- PC09 launched 12:08 PST as Kaggle notebook pc09-g-transfer-cpu (Copy & Edit of pc08-g-analysis-cpu, same inputs; notebook replaced by import, verified in the browser by SHA-256 86a047dcef043708; imported a second time before saving because keystrokes meant for the version-name field reached the editor), version "v1 G transfer post hoc". Accelerator None.

## 2026-12-06 12:23 PST: PC09 finished (POST HOC transfer-adjusted sensitivity analysis, experiment G). Exact output: results/pc09_v1/pc09_v1_log_clean.txt (SHA-256 e1c37f5584488271..., 489 lines, matches the Kaggle log page)

- Ran in 513.1 s. Reproduction check passed: the full-transfer (lambda = 1) coefficients and CIs equal PC08's corrected coefficients exactly (e.g. arteriolar age 0.8468 [-0.0149, 1.6910]).
- Empirical biomarker-specific lightness transfer (joint model with proj_E, age, sex, diabetes, camera; clipped to [0, 1]; 95% CI): arteriolar width 0.10 [0.00, 0.30] (15.1% of replicates clipped at 0); venular width 0.24 [0.07, 0.42]. Not interpretable for VD, FD and mean width (b_L about 0; ratios 9.4, 7.7, -5.5 before clipping), whose corrections are negligible at any lambda.
- Age coefficient (px per 10 y), no correction -> hue only -> lambda 0.04 / 0.10 / 0.20 -> empirical lambda -> full transfer: arteriolar 1.59 -> 1.88 -> 1.84 / 1.78 / 1.68 -> 1.78 [0.91, 2.62] -> 0.85 [-0.01, 1.69]; venular 1.27 -> 1.44 -> 1.39 / 1.32 / 1.19 -> 1.13 [0.29, 2.00] -> 0.16 [-0.70, 1.03]. Change from uncorrected at the empirical lambda: arteriolar +0.19 [-0.01, 0.34] (+12%), venular -0.14 [-0.37, 0.09] (-11%).
- Conclusion status (95% CI excludes 0) is identical to the uncorrected analysis in every scenario except full transfer, for every covariate and both A/V widths (age, sex, diabetes, any DR, hypertension, camera). From the lambda grid, the age association loses CI exclusion of 0 only for lambda between 0.45 and 0.50 or above (venular; lower limit 0.009 at 0.45, -0.054 at 0.50) and between 0.95 and 1.00 (arteriolar; 0.036 at 0.95, -0.015 at 1.00); both thresholds lie above the upper end of the empirical transfer interval (0.42 and 0.30).
- Camera (Nikon) coefficient, the non-biological comparison: arteriolar 6.72 -> 5.85 (hue only) -> 5.41 (empirical lambda, -19%, change [-2.50, -0.40]) -> 1.46 (full); venular 5.44 -> 4.81 -> 3.45 (-36%, [-3.46, -0.75]) -> -0.76. The hue correction alone removes 12-13% of the camera difference.
- Diabetes: arteriolar -6.98 raw, -6.95 at the empirical lambda (change +0.03 [-0.22, 0.32]); venular -3.49 -> -3.25 (CI includes 0 in every scenario, as uncorrected).
- Tertiles (RPS, pre-registered grouping): VD +0.0029 (0.23 SD) raw, +0.0024 to +0.0027 in all scenarios (CI excludes 0 throughout); FD +0.0061 raw, +0.0053 to +0.0061 (CI excludes 0 throughout). Arteriolar width +1.16 [-0.47, 2.61] raw, -0.74 [-2.08, 0.66] at the empirical lambda; venular -0.82 [-2.40, 0.75] raw, -0.90 [-2.41, 0.58] at the empirical lambda (hue only: -2.45 [-4.09, -0.89]); full transfer reverses both to +3.85 / +3.92.
- Reading: under the empirically informed partial-transfer scenarios, colour-associated measurement bias changes the A/V-width coefficients for age by about 11-12% and for sex and diabetes by under 8% at the empirical lambda, and changes no conclusion; it explains about 20-35% of the A/V-width difference between the two cameras. The large changes reported in PC08 occur only under the full-transfer assumption, which the data do not support. Figure: figures/fig_g_transfer.png (tools/fig_g_transfer.py, built only from the PC09 log; age and camera coefficients vs lambda with CI band, the empirical lambda interval, the uncorrected value and the pre-registered full-transfer point).

## 2026-12-06 12:48 PST: PC10 (experiment C completion, FIVES, CPU) built and mock-tested; plan fixed before any experiment-C feature result

- Purpose: complete pre-registration Section 7 and Amendment 4 item 5. This resolves the PC03 deviation (PC03 computed density and FD with one in-notebook box-counting implementation): PC10 runs AutoMorph's own M3 code (commit 9a953e5, unmodified create_datasets_macular_centred.py and create_datasets_disc_centred.py) on BOTH the AutoMorph vessel map and the manual mask. PC03's box-counting values are kept as a secondary comparison.
- Identical injection for both maps (fixed now): resize_binary = nearest-neighbour resize of the crop-resolution map to 912 x 912 (for the AutoMorph map this re-derives AutoMorph's 912 prediction from raw_binary, so both maps pass through the same step); optic disc = AutoMorph's disc map for that image (same for both maps), resized to 912 nearest; binary_process and binary_skeleton by AutoMorph's filter_frag code (remove_small_objects 30, skeletonize); empty artery/vein placeholders (the A/V family is not testable in C, pre-registered limitation; AutoMorph computes each family in its own try block); AutoMorph's optic_disc_centre; both whole-image M3 scripts. Manual masks aligned with AutoMorph's fundus_prep.process_without_gb exactly as in PC03. Targets: Vessel_density and Fractal_dimension (pre-registered); Average_width secondary. M3 values of -1 are missing.
- Analysis (fixed now): precision and IoU derived from Dice and sensitivity (precision = Dice x Se / (2 Se - Dice); IoU = Dice / (2 - Dice)); listing of the NaN/zero-Dice rows; pre-registered confirmatory check (SD of frozen BRSET RPS in FIVES >= 0.5 x 12.18); Bland-Altman per feature (bias, 95% limits of agreement, proportional-bias slope of error on mean, image bootstrap CIs, bias also in BRSET m_rep units); error and agreement (Dice, sensitivity, precision) regressed on RPS, L* and proj_E (each per SD within FIVES), adjusted for disease category, image-level bootstrap 2,000 resamples seed 11 (FIVES provides no public patient IDs, so images are the resampling unit; stated as a limitation), plus unadjusted coefficients and Spearman correlations; sensitivity analysis excluding AutoMorph M1 reject-graded images. Inputs: FIVES, pc03-fives-gpu output, pc01-pilot-gpu output (frozen PCA, E direction, BRSET margins).
- Files: tools/make_pc10.py with cell sources tools/pc10_cells/pc10_c1..c3.py -> notebooks/pc10_c_fives_m3_cpu.ipynb (sha256 9fa98928c743d169).
- Mock test with the REAL AutoMorph M3 code (tools/mock_test_pc10.py, results/mock_pc10_log.txt): 24 synthetic 1200 x 1200 vessel trees; manual = full tree, AutoMorph map = thin branches removed and vessels eroded more in darker images. All 48 trees processed (rc 0 for both scripts, 24 macular-centred per map), VD bias -0.0204 and FD bias -0.152 (expected negative), VD error slope on L* +0.0029 per SD [0.0019, 0.0040] (expected positive), M3 manual VD vs direct mask density r = 1.000; precision/IoU, category, M1-exclusion and Bland-Altman paths ran.
- PC10 launched 13:00 PST as Kaggle notebook pc10-c-fives-m3-cpu (new notebook; notebook verified in the browser by SHA-256 9fa98928c743d169 before import), version "v1 C FIVES M3 both maps". Inputs: FIVES dataset (nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation), pc03-fives-gpu output, pc01-pilot-gpu output. Accelerator None, internet ON.

## 2026-12-06 13:27 PST: PC10 finished (experiment C, FIVES, AutoMorph M3 on both maps). Exact output: results/pc10_v1/pc10_v1_log_clean.txt (SHA-256 76ffed253ead398a..., 123 lines, matches the Kaggle log page)

- Ran in 1,834 s. 800 images, all with AutoMorph maps; 8 M3 jobs (4 groups x 2 maps), all scripts rc 0, 0 build errors; optic_disc_centre classified 778 images macular-centred and 22 disc-centred, identically for both maps; 1,600 M3 rows; Vessel_density non-missing 796 (AutoMorph map) and 798 (manual).
- NaN/zero-Dice rows (all glaucoma): te_122_G (Dice 0, AutoMorph VD 0.0001 vs manual 0.0097, L* 14.5) and tr_316_G (Dice 0, 0.00001 vs 0.0094, L* 33.8) are AutoMorph segmentation failures; tr_447_G (Dice NaN) and tr_448_G (Dice 0) have an empty manual mask inside the FOV after alignment and are extremely dark (L* 6.1).
- Agreement (mean): Dice 0.798, sensitivity 0.696, specificity 0.998, precision 0.976, IoU 0.683 (medians 0.847, 0.748, 0.999, 0.983, 0.735). By category (Dice / sens / precision / IoU): A 0.837/0.741/0.979/0.729; D 0.763/0.644/0.970/0.633; G 0.728/0.618/0.977/0.606; N 0.864/0.779/0.978/0.764. AutoMorph is precise but misses vessels (under-segmentation).
- Pre-registered confirmatory check: SD of frozen BRSET RPS in FIVES 12.32 >= 0.5 x 12.18 = 6.09 -> experiment C is CONFIRMATORY. RPS by category (mean, SD): A 11.95 (7.85), D 16.22 (9.57), G 30.79 (11.14), N 24.83 (10.77); L* A 36.3, D 28.8, G 18.7, N 23.8.
- Bland-Altman (AutoMorph minus manual, AutoMorph M3 on both; image bootstrap 95% CI): vessel density bias -0.0197 [-0.0201, -0.0192] (AutoMorph 0.0566 vs manual 0.0761, -25.8%; -13.2 BRSET m_rep), 95% LoA [-0.0332, -0.0061], proportional-bias slope +0.138 [0.112, 0.166], r 0.950; fractal dimension bias -0.0576 [-0.0623, -0.0531] (-4.0%; -14.3 m_rep), LoA [-0.185, 0.070], slope +0.579 [0.490, 0.669], r 0.929; mean width (secondary) bias -15.3 [-16.1, -14.6], LoA [-36.5, 5.9], slope -0.136 [-0.252, -0.020], r 0.614. Mean error by category: VD A -0.0172, D -0.0221, G -0.0210, N -0.0183; FD A -0.048, D -0.068, G -0.085, N -0.030.
- Error and agreement on appearance (per SD within FIVES; adjusted for category; image bootstrap 95% CI):
  - VD error: RPS -0.00133 [-0.00195, -0.00075] (-0.89 BRSET m_rep, -0.11 BRSET between-person SD per SD); L* +0.00179 [0.00111, 0.00245] (+1.20 m_rep); proj_E +0.00045 [-0.00008, 0.00100] (n.s.).
  - FD error: RPS -0.0160 [-0.0231, -0.0100] (-3.98 m_rep, -0.41 SD); L* +0.0125 [0.0068, 0.0188] (+3.10 m_rep); proj_E -0.0042 [-0.0097, 0.0007] (n.s.).
  - Mean-width error: RPS -1.82 [-2.91, -0.85]; L* +2.22 [1.32, 3.16]; proj_E n.s.
  - Dice: RPS -0.038 [-0.052, -0.025]; L* +0.027 [0.015, 0.040]. Sensitivity: RPS -0.042, L* +0.033 (both CIs exclude 0). Precision: RPS -0.004 [-0.009, -0.0002], proj_E -0.0054 [-0.0081, -0.0027], L* n.s.
  - Spearman (unadjusted): VD error vs RPS -0.21, vs L* +0.26; Dice vs RPS -0.23, vs L* +0.24.
- Reading: in natural images, darker and more pigmented fundi are segmented less completely by AutoMorph, so vessel density and fractal dimension are underestimated more, within disease category. The size per SD of natural appearance (about 1 m_rep for VD, 3-4 m_rep for FD) is larger than the synthetic E10 effect in experiment B (VD -0.27 m_rep, FD -0.47 m_rep for a shift of about 1 SD of L*). Natural appearance differences carry other image properties (exposure, contrast, media clarity, disease severity within category), so C is observational; together with the PC08/PC09 transfer check this says controlled global colour shifts do not reproduce natural appearance effects.
- PC03 box-counting comparison: mean error VD -0.0247, FD -0.0680; correlation with the M3 errors r 0.989 (VD) and 0.715 (FD).
- BUG (found on reading the log): the M1-exclusion sensitivity analysis excluded nothing. PC10 matched AutoMorph M1 grades on the Name column, which holds the full image path, so all 800 grades were missing (log line 43, "M1 {nan: 800}") and the "excluded" rows equal the primary ones. The PC10 mock did not catch this because its synthetic M1 file used bare file names. Fix: PC10b (below). All other PC10 results are unaffected (they do not use M1).

## 2026-12-06 13:27 PST: PC10b (fix of the PC10 M1-exclusion analysis) built and mock-tested

- tools/make_pc10b.py with tools/pc10b_cells/pc10b_c1.py -> notebooks/pc10b_c_m1_fix_cpu.ipynb (sha256 a5659125fe68e2d3). Matches M1 grades on the file stem (basename without extension) and reruns the PC10 regressions (same outcomes, appearance variables per SD of the full-FIVES variable, category adjustment, image bootstrap 2,000, seed 11) on images not graded reject, plus Bland-Altman bias without rejects, M1 grade by category, reject share by RPS tertile (descriptive) and Dice by grade.
- Mock test (tools/mock_test_pc10b.py, results/mock_pc10b_log.txt) on the PC10 mock outputs with M1 names rewritten as full paths: 24 of 24 grades matched, 1 reject excluded, n 23.
- Inputs: pc10-c-fives-m3-cpu output, pc03-fives-gpu output.
- PC10b launched 13:31 PST as Kaggle notebook pc10b-c-m1-fix-cpu (notebook verified in the browser by SHA-256 a5659125fe68e2d3), version "v1 C M1 exclusion fix". Inputs: pc10-c-fives-m3-cpu and pc03-fives-gpu outputs. CPU.

## 2026-12-06 13:40 PST: PC10b finished (experiment C, M1-exclusion sensitivity analysis, fixed). Exact output: results/pc10b_v1/pc10b_v1_log_clean.txt (SHA-256 30113604b7de961b..., 51 lines, matches the Kaggle log page)

- Ran in 28.1 s. M1 grades matched for 800 of 800 images: good 453, usable 184, reject 163 (same counts as PC03). Reject by category: A 12, D 48, G 87, N 16 (of 200 each). Reject share by frozen-RPS tertile (descriptive): low 0.097, mid 0.098, high 0.416 (about 4.3 times higher in the most pigmented third). Mean Dice by grade: good 0.869, usable 0.785, reject 0.614.
- Without reject-graded images (n 637; per SD of the full-FIVES appearance variable; adjusted for category; image bootstrap 95% CI):
  - VD error: RPS -0.00102 [-0.00163, -0.00040] (77% of the all-image estimate; -0.68 BRSET m_rep); L* +0.00147 [0.00075, 0.00212]; proj_E +0.00099 [0.00043, 0.00152] (now CI excludes 0).
  - FD error: RPS -0.00298 [-0.00531, -0.00062] (19% of the all-image estimate; -0.74 m_rep); L* +0.0016 [-0.0011, 0.0041] (n.s.); proj_E n.s.
  - Mean-width error: RPS n.s.; L* +0.85 [0.12, 1.60]; proj_E +1.90 [1.17, 2.60].
  - Dice, sensitivity: no appearance coefficient excludes 0 (Dice on RPS -0.0063 [-0.0122, 0.0003], 16% of the all-image estimate). Precision: proj_E -0.0075 [-0.0100, -0.0051].
  - Bland-Altman bias without rejects: VD -0.0184 (LoA [-0.0299, -0.0068]); FD -0.0400 (LoA [-0.0921, 0.0121]); mean width -12.6 (LoA [-26.5, 1.2]).
- Reading: much of the pigmentation-associated loss of segmentation completeness in FIVES comes from images that AutoMorph's own quality grader rejects, and those rejections are concentrated in the most pigmented third (4.3x) and in glaucoma. After quality gating, the vessel-density underestimation still grows with pigmentation and darkness (about three quarters of the all-image slope remains), while the fractal-dimension and Dice associations mostly disappear. Quality gating therefore trades measurement bias for selection bias: excluding rejects removes pigmented eyes disproportionately. Both findings belong in the paper; experiment C remains observational (disease severity, exposure and media clarity differ with appearance).
