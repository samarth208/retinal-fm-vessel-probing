# Image resolution study: experiment log

Experiments and protocol decisions only. Aggregates only; no per-image BRSET values.

## 2026-12-23 18:00 PST: steps 2 and 3 done, protocol drafted
- Literature check and AutoMorph code check done.
- Protocol drafted in preregistration.md. Status: draft, not time-stamped, not published.
- No Paper 2 image, segmentation or feature has been generated.
- Proposed differences from the initial plan: (1) R1 scale 75% replaced by 18%, because AutoMorph resizes to 912, 720 and 512 px; (2) R2 done by exact rescaling with a 20-image check instead of an M3 rerun; (3) R3 confirmatory test moved to BRSET images never run through AutoMorph; (4) H3 split into H3a (units differ) and H3b (calibration sufficient or not); (5) R5 limited to 200 images.

## 2026-12-23 21:30 PST: second literature check; R6 and R7 added to the draft protocol
- No earlier comparison of corrections for mixed resolution in retinal vessel measurement, and no survey of how AutoMorph studies report resolution, was found.
- R6 added: five remedies tested against a known answer, using full-resolution and reduced copies of the same held-out images.
- R7 added: methodological survey of published AutoMorph studies.
- H3b reworded: image-size adjustment is a comparator, not the truth. H4 added.
- Compute estimate now 22.5 to 24.5 GPU session hours. Status unchanged: draft, not time-stamped, not pushed. No Paper 2 data generated.

## 2026-12-23 21:33 PST: third literature check; novelty claim narrowed
- Yii et al 2025 (read in full) already compared three magnification corrections on one vessel-width association. R6 is now described as new for image resolution only (protocol Sections 15 and 16).
- van der Heide et al 2026: full text not reached; publisher preview shows a comparison of 15 tools, no sign of a survey of studies.
- No change to design, hypotheses, margins or compute. Draft still not time-stamped or pushed. No Paper 2 data generated.

## 2026-12-24 09:51 PST: two corrections to R6 in the draft protocol, before approval
- Disc-based calibration of the planted low-resolution copies now uses a factor estimated from those copies. The earlier wording would have applied the factor of the real 951 x 874 group, which includes a field-of-view or magnification difference that the copies do not have, and would have biased that remedy.
- The confidence interval of the bias is now defined (patients and assignments resampled together, 2,000 replicates); the earlier wording did not define it.
- Draft still not time-stamped or pushed. No Paper 2 data generated.

## 2026-12-24 10:21 PST: draft protocol revised before approval (R6 primary); pd00 built and mock-tested
- R6 (comparison of corrections) is now the primary experiment, at two small sizes: S880 (crop about 880 px) and S18 (about 521 px). R3 is secondary confirmatory; R4 moves to the supplement. The R1 32% condition is replaced by S880 so that R1 and R6 use the same sizes.
- Wording: "full-resolution reference" instead of "known answer"; "relative optic-disc normalisation" instead of physical calibration. R6 disc factors come from the R1 sample. Margin sensitivity +/- 0.25 and +/- 1.0 added; +/- 0.5 decides.
- Images whose original is graded reject are excluded, as in Paper 1 (the earlier draft kept them, which would not have matched).
- Design calculation on invented data (seed 2027 and seeds 0 to 3; no BRSET values): with 700 patients and one mixture per replicate the 98.75% half-width for size adjustment was 0.56 to 0.59, wider than the 0.5 margin; with 1,200 patients and 10 mixtures 0.30 to 0.33. Changes made: R6 pools the Paper 1 and held-out images, averages 10 mixtures per replicate, main setting 10% share and 25-year gap.
- Compute estimate now 27.3 to 29.8 GPU session hours and 16.6 to 24.8 CPU hours for about 11,300 inputs.
- tools/make_pd00.py -> notebooks/pd00_feasibility_counts_cpu.ipynb (sha256 9f40f8f5837d10e2). Counts only, from BRSET metadata and image headers. Mock test on invented data passed (results/mock_pd00_log.txt). Not yet run on Kaggle.
- Protocol still a draft: not time-stamped, not pushed. No Paper 2 image has been made or processed.

## 2026-12-24 10:26 PST: draft protocol, second revision before approval
- Patients in the R1 sample are excluded from R6. The R1 sample is drawn first from patients who cannot enter R6. Previously analysed and newly processed images are reported separately; R6 is not described as unseen validation.
- Mixtures are assigned by patient; all images of a resampled patient stay together.
- Reduced copies are never excluded for their own quality grade. Added: rejection and failure rates at each size, and the main R6 classification repeated in images that pass at both resolutions.
- The R3 minimum is now 30 patients, not 30 images. Compute estimate 27.7 to 30.2 GPU session hours for about 11,450 inputs.
- pd00 rebuilt (sha256 f637b669a46a79ec): R3 rule by patients, count of images available for R1. Mock test passed. Not yet run on Kaggle.
- Protocol still a draft: not time-stamped, not pushed. No Paper 2 image has been made or processed.

## 2026-12-24 10:50 PST: draft protocol, third revision before approval (no extra GPU time)
- R6: added the split of the bias into scale error and segmentation error, coefficient error with CIs and sign, and a description of patients whose reduced copies are rejected.
- R4: the simulated populations are replaced by a null-association test on the R6 outputs (random patient split, true association zero, reduced copies in one group only).
- Considered and not added: a second pipeline, blur conditions, further corrections. A dataset with manual artery and vein tracing (Fundus-AVSeg, doi 10.6084/m9.figshare.27938034) is under consideration for R5.
- Protocol still a draft: not time-stamped, not pushed. No Paper 2 image has been made or processed.

## 2026-12-24 10:53 PST: draft protocol, fourth revision before approval (field norms, R5)
- R5 now uses Fundus-AVSeg (100 images with manual artery and vein tracing) instead of FIVES, which has no artery and vein labels. AutoMorph only; no second pipeline.
- Added ICC(2,1) and Bland-Altman analysis to R1, R5 and R6 (used in the AutoMorph validation, Zhou 2022, and in SIVA, IVAN and VAMPIRE comparisons; also used in Paper 1). The earlier draft of this protocol had omitted them.
- Added CRAE, CRVE and AVR as descriptive outcomes in R6, a comparison of complete and incomplete cases in R3, and the reporting guidelines (GRRAS, CLAIM 2024, STROBE, PRISMA-ScR items for R7).
- Compute estimate 26.5 to 28.9 GPU session hours for about 10,950 inputs.
- Protocol still a draft: not time-stamped, not pushed. Fundus-AVSeg not downloaded. No Paper 2 image has been made or processed.

## 2026-12-24 10:55 PST: draft protocol, wording of the statistics fixed before approval
- Agreement statistics: absolute-agreement ICC, 95% CIs, separate results for each size and correction, limits of agreement that allow several images per patient (Bland and Altman 2007), and a one-image-per-patient sensitivity analysis.
- Conclusions limited to AutoMorph at the fixed commit; a second pipeline would be a labelled exploratory amendment. R7 is informed by PRISMA-ScR items, with no claim of full compliance.
- No experiment, sample or hypothesis changed. Protocol still a draft: not time-stamped, not pushed. No Paper 2 image has been made or processed.

## 2026-12-24 11:06 PST: pd00 launched
- Kaggle notebook pd00-feasibility-counts-cpu, version 1, private, no accelerator. Copy of pc12-scale-checks-cpu to inherit its inputs; code replaced by import of notebooks/pd00_feasibility_counts_cpu.ipynb (sha256 f637b669a46a79ec, verified in the browser before import).

## 2026-12-24 11:27 PST: pd00 finished; protocol version 1 approved by the author and time-stamped
- pd00 v1 ran successfully in 622.8 s (output: results/pd00_v1/pd00_v1_log.txt). Paper 1 set and complete cases reproduced (2,425 and 1,212). Held-out set: 2,971 images, 2,597 patients; 951 x 874 complete cases: 85 images, 76 patients (minimum 30: met). R6 candidates: 1,311 images, 1,162 patients; about 1,031 patients after removing R1 patients. A 25-year gap at a 10% share is reachable.
- Precision at 1,000 patients and an age SD of 16.5 years (invented data): 98.75% half-width 0.10 to 0.29 for division by image size, 0.16 to 0.21 for size adjustment, 0.24 to 0.68 for common resolution. The design is unchanged.
- Compute updated to the counted sizes: about 9,380 inputs, 22.7 to 24.7 GPU session hours.
- Protocol version 1 fixed. No Paper 2 image has been made or processed.

## 2026-12-24 11:29 PST: protocol version 1 published
- GitHub samarth208/retinal-fm-vessel-probing, paper_d/preregistration.md, commit cd56e9b. SHA-256 of the public file 8575b1dc5377362e, equal to the local file. No Paper 2 image had been made or processed at this point.

## 2026-12-24 11:35 PST: pd01 launched; pd02 built and mock-tested
- pd01-freeze-cpu version 1 launched on Kaggle (private, no accelerator; inputs inherited from pc12-scale-checks-cpu; notebook sha256 f54d1abf557dbc04, verified before import). It freezes the S880 scale, group disc factors, bounds and margins in grid units, and writes the R1, R6 and held-out image lists (kept on Kaggle). It stops if the AutoMorph-unit margins differ from Paper 1. Mock test passed (results/mock_pd01_log.txt).
- Operational detail fixed before any result: a disc mask counts if its relative diameter is 0.04 to 0.40, as in Paper 1 (PC12); groups with fewer than 30 images use the ratio of median crop diameters.
- pd02_r1_gpu.ipynb (sha256 0fa008dde43a920b): 300 images x 5 sizes, 15 chunks of 100 inputs, first chunk is the technical check; prints completeness and quality grades only. Mock test passed (results/mock_pd02_log.txt). Not launched; waits for pd01.

## 2026-12-24 11:51 PST: design calculation code saved
- The R6 design calculations quoted above were first run interactively. A cleaned script (tools/design_calculation_r6.py) was written afterwards and rerun (output: results/design_calculation_r6_log.txt). It is a reconstruction, so values can differ slightly from the quoted ones. Invented data only.
- results/pd00_v1/pd00_v1_log.txt holds the notebook's printed output; Kaggle's own start-up and conversion messages were left out.

## 2026-12-24 11:52 PST: pd01 finished; quantities frozen (protocol Section 13, step 3)
- pd01 v1 ran successfully in 779.3 s (output: results/pd01_v1/pd01_v1_log.txt). AutoMorph-unit margins equal Paper 1.
- S880 scale 0.305344 (880 / 2,882 px median crop of the reference group). S18 0.18.
- Margins in grid units: mean width 0.059124, arteriolar 0.058060, venular 0.064729; VD 0.001492, FD 0.004030.
- Calibrated pixel size (mm): Canon 2390x1880 0.00998, 2420x1880 0.01025, 2984x2304 0.00800, 951x874 0.03163, Nikon 2672x2056 0.01020; image-size rule for the three groups under 30 images. For 951x874 the disc rule gives 0.03163 and the image-size rule 0.02517.
- R1: 300 images, 283 patients (169 images from patients outside R6). R6: 1,165 images, 1,035 patients (held-out 725 images, 619 patients; Paper 1 set 440 images, 416 patients).
- Note: the median crop of the 951x874 group is 916 px; the "about 880 px" in the protocol is the mean implied by the mean scale factor. The S880 target of 880 px is kept as pre-specified.

## 2026-12-24 11:55 PST: pd02 launched (R1, step 4)
- Kaggle notebook pd02-r1-gpu, version 1, private, GPU T4 x2, internet on; inputs BRSET, pd01-freeze-cpu and pc01-pilot-gpu (inherited from the copied notebook, not used). Code imported from notebooks/pd02_r1_gpu.ipynb (sha256 0fa008dde43a920b, verified before import). First line printed as expected: 300 images, 283 patients, scales 1, 0.5, 0.30534, 0.25, 0.18; Pillow 13.0.0.

## 2026-12-24 12:43 PST: pd02 checked while running; pd03, pd04 and pd05 built and mock-tested
- pd02: chunks 00 to 04 done (500 of 1,500 inputs), all return code 0, 100 of 100 cropped, graded, skeleton, artery and disc outputs each; 887 to 956 s per chunk per GPU (about 4.6 s per input of session time).
- tools/make_seg.py builds three notebooks with the pd02 runner: pd03 held-out originals (2,971 files, unaltered; sha256 9be54a4b7fa295dd), pd04 held-out set at the common resolution (scale 880 / frozen median crop of each group, at most 1; sha256 63ca4a8a070fbd30), pd05 remaining R6 copies (725 + 440 x 2 = 1,605; sha256 0835a1bd09255cdc). Mock test passed (results/mock_seg_log.txt).
- Operational detail fixed before any result: the common resolution uses one scale per camera x image-size group, so the reference group is reduced by exactly S880 and the 951x874 group by 880 / 916.

## 2026-12-24 12:44 PST: pd03 launched (held-out originals, step 5)
- Kaggle notebook pd03-heldout-orig-gpu, version 1, private, GPU T4 x2, internet on; copy of pd02-r1-gpu for its inputs (BRSET, pd01-freeze-cpu, pc01-pilot-gpu not used). Code imported from notebooks/pd03_heldout_orig_gpu.ipynb (sha256 9be54a4b7fa295dd, verified before import). First line as expected: 2,971 inputs, 2,971 images, files unaltered.

## 2026-12-24 14:17 PST: pd02 finished; pd05 and pd06 launched; feature notebooks built
- pd02 v1 finished in 7,308.8 s (summary: results/pd02_v1/pd02_v1_summary.txt). 15 of 15 chunks, all return code 0. Cropping, grading and disc 100% at every size. Vessel, artery and vein maps 100% at c100 and S880, 99.7% at s50, s25 and s18 (chunk09 gave 97 of 100). Technical check at S880 1.0 (needs 0.80). No image graded reject (grade 2) at any size; grade 0/1: c100 260/40, s50 261/39, S880 262/38, s25 261/39, s18 260/40. Median crops 2,882, 1,440, 880, 720 and 520 px. 9.15 GPU s per input per GPU, 4.86 s of session time per input.
- pd05-r6-copies-gpu version 1 launched at about 14:12 PST (private, GPU T4 x2; notebook sha256 0835a1bd09255cdc). First line as expected: 1,605 inputs (1,165 at 0.18, 440 at 0.30534).
- tools/make_m3.py builds the AutoMorph feature notebooks (CPU) from the Paper 1 feature code, unchanged. Not run end to end in a mock test (a required package is missing on the test machine); the setup cell was tested. Split into parts from the Paper 1 timing of about 13 s per image: pd06 (R1) 2, pd07 (held-out originals) 3, pd08 (held-out common resolution) 3, pd09 (R6) 2. They print counts only, no measurements. The earlier builds with fewer parts were never run (pd06 and pd09 kept in notebooks/superseded, the others overwritten).
- pd06-r1-features-0-cpu (sha256 c944f659ad4705a5) and pd06-r1-features-1-cpu (sha256 c85229ff88f7b513) version 1 launched at about 14:16 PST, private, no accelerator, input pd02-r1-gpu; hashes verified before import. Part 0 found its 8 of 15 chunks with 100 files each and the fixed AutoMorph commit; part 1 had started when last checked.
- Running: pd03, pd05, pd06 (2 parts). Not launched: pd04, pd07, pd08, pd09. No R3 or R6 measurement has been computed or viewed.

## 2026-12-24 16:42 PST: pd05 and pd06 finished; pd04 and pd09 launched
- pd05 v1 finished in 6,100.8 s (results/pd05_v1/pd05_v1_summary.txt). 17 of 17 chunks. Vessel, artery and vein maps for 1,164 of 1,165 copies at S18 and 440 of 440 at S880. Quality grade 0/1/2: S18 970/187/8, S880 376/64/0. The 8 copies graded reject stay in the analysis (protocol: reduced copies are never excluded for their own grade).
- pd06 v1 finished, both parts (7,443.8 s and 4,346.7 s; results/pd06_v1/pd06_v1_summary.txt). 1,497 rows from 1,500 inputs; the 3 missing are the inputs without vessel maps in pd02. Vessel density, fractal dimension and widths complete in every row. CRAE available for few images: 45 of 300 at c100, 48 of 299 at s50, 51 of 300 at S880, 62 of 299 at s25, 54 of 299 at s18. CRAE, CRVE and AVR are descriptive in the protocol. No R1 measurement has been analyzed yet.
- pd03 checked while running: 20 of 30 chunks done, all return code 0; one missing vessel map (chunk16).
- Launched, all private, code hashes verified before import: pd09-r6-features-0-cpu (aee027668a76d2e4) and pd09-r6-features-1-cpu (4aabbd602ebd9c17), no accelerator, input pd05-r6-copies-gpu; pd04-heldout-common-gpu (63ca4a8a070fbd30), GPU T4 x2, 2,971 inputs, scales about 0.31 to 0.36, and 0.96 for the 951x874 group.
- Not launched: pd07, pd08. No R3 or R6 measurement has been viewed.

## 2026-12-24 18:13 PST: full notebook logs saved
- Complete Kaggle logs added for pd02, pd05 and pd06 (both parts): results/pd02_v1/pd02_v1_full_log.txt (sha256 3bbaf98345c0781f), results/pd05_v1/pd05_v1_full_log.txt (70309b645bf734c1), results/pd06_v1/pd06_v1_part0_full_log.txt (1d311f1530274794) and pd06_v1_part1_full_log.txt (b0cd8cef57b46bba). Each hash equals the hash of the log text shown on Kaggle, with blank lines between entries removed. The earlier summary files are kept.
- pd00 and pd01 logs already hold all printed output; only Kaggle's start-up and conversion messages are left out.
- From now on the full log is saved for every notebook.

## 2026-12-24 18:20 PST: pd03 and pd09 finished; pd07 launched
- pd03 v1 finished in 19,483.2 s. 30 of 30 chunks, all return code 0. Vessel, artery and vein maps for 2,970 of 2,971 images, disc 2,971. Quality grade 0/1/2: 2,321/612/38; the 38 originals graded reject are excluded from the analysis by the protocol. Median crop 2,480 px. 6.55 s of session time per input.
- pd09 v1 finished (5,144.2 s and 5,367.7 s). 805 + 799 = 1,604 rows from 1,605 inputs (S18 1,164, S880 440); the missing one has no vessel map. Vessel density, fractal dimension, mean width and venular width complete in every row; arteriolar width missing in 1 S18 row. CRAE available in 235 of 1,164 (S18) and 86 of 440 (S880). Counts only; no measurement viewed.
- pd07-orig-features-0-cpu, -1-cpu and -2-cpu version 1 launched, private, no accelerator, input pd03-heldout-orig-gpu; sha256 2cf8232fa879a550, ed1e34e3ca64ca0d, d7d4b69dd49af2a8, verified before import. Parts 0 and 2 found 10 of 30 chunks each; part 1 was still starting when last checked.
- pd04 checked while running: 13 of 30 chunks done at about 5,650 s, last three all return code 0.
- To do: save the full logs of pd03 and pd09. Not launched: pd08.

## 2026-12-24 18:32 PST: pd10 (R1 analysis) built and mock-tested, before any R1 measurement was read
- tools/make_pd10.py, notebooks/pd10_r1_analysis_cpu.ipynb (sha256 84158ba25feec7c9). Mock test on invented inputs passed (results/mock_pd10_log.txt): means, ICC(2,1), limits of agreement and bootstrap intervals equal direct calculations.
- Operational details fixed before any result, where the protocol leaves a choice: (1) the bootstrap, p-value, Holm step and classification order follow the Paper 1 code; (2) the implausible-value bounds apply to every biomarker, control and reduced copy alike, and a pair is used if both values remain; (3) the disc check flags a size if the change of the median relative diameter or the mean paired change exceeds 5%, and the R6 disc factor is the ratio of median disc diameters in pixels; (4) a disc mask counts if its relative diameter is 0.04 to 0.40, as in pd01.
- Added, not in the protocol: the full-size control is compared with the Paper 1 output of the same photographs, to show the effect of the JPEG step and the newer software. It decides nothing.

## 2026-12-24 18:38 PST: pd10 launched; R1 main results read (disc check still running)
- pd10-r1-analysis-cpu version 1, private, no accelerator, code hash 84158ba25feec7c9 verified before import; copy of pc12-scale-checks-cpu for its Paper 1 inputs, plus pd01, pd02 and both pd06 parts. 300 images, 283 patients, 1,497 rows; no value outside the frozen bounds, so results without the bounds are identical.
- **H1 not supported.** All three widths robust at 50%. At S880 mean width robust (+0.0511 grid units, 95% CI 0.0466 to 0.0555, margin 0.0591), arteriolar width sensitive (+0.0742, 0.0677 to 0.0810, margin 0.0581) and venular width sensitive (+0.0681, 0.0613 to 0.0749, margin 0.0647). In percent: +1.0, +1.7 and +1.4.
- **H2 not supported.** At S18 fractal dimension is sensitive with a decrease (-0.0081, -0.0087 to -0.0076, margin 0.0040), but vessel density is sensitive with an increase (+0.0031, 0.0029 to 0.0034, margin 0.0015), opposite to the prediction.
- S18 widths: mean +0.501, arteriolar +0.324, venular +0.371 grid units (+10.1%, +7.3%, +7.4%). 25% widths sensitive (+1.9% to +2.7%), VD and FD robust.
- ICC(2,1) with the control: 0.994 to 0.997 at 50%; 0.974 to 0.997 at S880; 0.958 to 0.994 at 25%; 0.619 to 0.971 at S18 (mean width 0.619, arteriolar 0.729, venular 0.749).
- Default AU change at S880, geometric mean: arteriolar -68.95% (scale part -69.46%, segmentation part +1.68%); at S18 -80.66% (scale part -81.99%, segmentation part +7.38%).
- One image per patient (283): the same classes.
- Still running: disc check, R6 disc factors, control against Paper 1. Full log of pd10 to be saved when it ends. The protocol, H4 and its predictions are unchanged.
- Full logs saved, hashes equal to Kaggle: results/pd03_v1/pd03_v1_full_log.txt (53229f221533de9a), results/pd09_v1/pd09_v1_part0_full_log.txt (ef8f64c2c5454495), pd09_v1_part1_full_log.txt (0171b6b36ba0e012).

## 2026-12-24 20:08 PST: pd10 finished (R1 disc check and R6 disc factors); pd04 and pd07 progress
- pd10 v1 ran successfully in 197.7 s.
- **Disc check (protocol Section 5): not above 5% at S880 or S18.** Change of the median relative disc diameter -2.1% at S880 and -3.3% at S18; mean paired change -3.0% (95% CI -3.7 to -2.2) and -5.0% (-5.9 to -4.1). The S18 value is -4.990%, just under the limit, and its CI includes 5%. At 25% it is -5.2%. The disc therefore looks slightly smaller as resolution falls.
- **Disc factors for R6, frozen now:** S880 3.333 (true pixel factor 3.275, error +1.8%), S18 5.742 (true 5.556, error +3.4%). Exact values in r1_summary.json on Kaggle.
- Control against the Paper 1 output (not in the protocol): changes at most 0.09% of the mean, all below 8% of the margin, ICC 0.997 to 0.999. The JPEG step and newer software have no material effect.
- pd04: 30 of 30 chunks, all return code 0; vessel maps 2,969 of 2,971, disc 2,971; grade 0/1/2 2,367/560/44. Kaggle was still saving the output when last checked.
- pd07 part 0 finished (6,528.8 s, 1,000 rows, all primary biomarkers complete); parts 1 and 2 running (8 and 6 of 10 chunks).

## 2026-12-24 20:26 PST: pd04 finished; pd08 launched; two of three pd07 parts finished
- pd04 v1 ran successfully in 12,142.2 s: 2,971 inputs, vessel maps 2,969, disc 2,971; quality grade 0/1/2 2,367/560/44; median crop 880 px; 4.08 s of session time per input.
- pd07 part 1 finished in 7,395.5 s: 999 rows (one image without a vessel map), all primary biomarkers complete, CRAE available in 229; part 0: 1,000 rows, CRAE in 230. Part 2 running, 7 of 10 chunks. Counts only; no R3 or R6 measurement viewed.
- pd08-common-features-0-cpu, -1-cpu and -2-cpu version 1 launched, private, no accelerator, input pd04-heldout-common-gpu; sha256 a63d98ccf60206c4, 3577eaf4a2892abc, 163f10b3180a73b8, verified before import. Parts 0 and 2 found 10 of 30 chunks each; part 1 was still starting when last checked.
- Full logs saved, hashes equal to Kaggle: results/pd04_v1/pd04_v1_full_log.txt (2687c3c31a5543cd), results/pd07_v1/pd07_v1_part0_full_log.txt (8dbb7cbf76eb2bfc), pd07_v1_part1_full_log.txt (2b6d9f550f01e68f), and results/pd10_v1/pd10_v1_full_log.txt (d200373238461202).

## 2026-12-24 20:50 PST: pd11 (R6, R4 and R3 analysis) built and mock-tested, before any R3 or R6 measurement was read
- tools/make_pd11.py, notebooks/pd11_main_analysis_cpu.ipynb (sha256 61fe17ee8c910707). One notebook, to be run once after pd07 and pd08 finish. Mock test on invented inputs with planted effects passed (tools/mock_test_pd11.py, results/mock_pd11_log.txt): all six R6 coefficients for every biomarker, the R3 coefficients and a bootstrap replicate equal direct least squares; planted failures and successes were classified correctly.
- Choices fixed now where the protocol leaves them open. R6: (1) the reference is computed in the same unit as each correction (AutoMorph units for default and disc, grid units for the others), and % of mean uses the mean of the analysed values; (2) a resampled patient counts as a new patient in each draw; (3) patients are ranked by a random term plus a tilt towards young age, and taken until the target share of images is reached; the tilt is tuned until the target age gap is reached, or set to its maximum; gap 0 is a random draw; (4) the same mixtures serve all biomarkers, sizes and corrections; images without a usable pair are left out of the fit; (5) the point estimate is the mean of 1,000 mixtures in the original sample, the interval comes from 2,000 patient resamples with 10 new mixtures each; (6) classes for secondary settings also use 98.75% intervals; (7) recovery of single measurements is not defined for size adjustment, which changes the model and not the value; common resolution has the same single values as division by image size.
- R4: patient means, difference between the two random groups in % of the mean, heteroscedasticity-robust (HC1) test, two-sided 5%.
- R3: (1) the size-adjusted model has one indicator for every camera and image-size group present; (2) the +/-10% shift is applied to the pixel size of the 951x874 group only, because shifting all groups equally changes nothing; (3) calibration of each image divides the frozen reference disc diameter by the image's own disc diameter; (4) the R1 change removed from the 951x874 images is the mean S880 change in grid units.
- No R3 or R6 measurement has been read.

## 2026-12-24 20:52 PST: pd11 transferred, not launched
- The notebook text held in the Kaggle browser session has the hash 61fe17ee8c910707, equal to the tested file. It is launched once, after pd07 part 2 and pd08 parts 0 to 2 have finished and their row counts are checked.
- pd07 part 2 checked while running: 8 of 10 chunks at 9,205 s.
- Kaggle version id of pd10-r1-analysis-cpu v1, the notebook to copy for the pd11 inputs: 387737833.

## 2026-12-24 22:55 PST: pd07 finished; pd08 parts 1 and 2 finished
- pd07 part 2 finished in 10,019.9 s: 971 rows, all return codes 0, all primary biomarkers complete, CRAE in 234. pd07 total: 1,000 + 999 + 971 = 2,970 rows for 2,971 images; the missing one has no vessel map.
- pd08 part 1 finished in 7,259.9 s: 999 rows, CRAE in 248. Part 2 finished in 8,527.7 s: 970 rows, CRAE in 252. All return codes 0, all primary biomarkers complete. Part 0 still running, 9 of 10 chunks done.
- Full logs saved, hashes equal to Kaggle: results/pd07_v1/pd07_v1_part2_full_log.txt (90c26f0bb9bda656), results/pd08_v1/pd08_v1_part1_full_log.txt (69f4dab3f65297f4), pd08_v1_part2_full_log.txt (117903f82d1cf328).
- pd11-main-analysis-cpu prepared on Kaggle from the notebook with hash 61fe17ee8c910707, not run; waiting for pd08 part 0. No R3 or R6 measurement viewed.

## 2026-12-24 23:06 PST: all processing finished; pd11 (main analysis) launched
- pd08 part 0 finished in 9,421.5 s: 1,000 rows, all return codes 0, all primary biomarkers complete, CRAE in 250. pd08 total: 1,000 + 999 + 970 = 2,969 rows for 2,971 images; the two missing images have no vessel map at the common resolution. Full log: results/pd08_v1/pd08_v1_part0_full_log.txt (b5ea8347075439d7), hash equal to Kaggle.
- pd11-main-analysis-cpu version 1 launched once, private, no accelerator. Code hash 61fe17ee8c910707 verified before import. Inputs checked: pd01, pd03, pd04, pd05, pd07 (3 parts), pd08 (3 parts), pd09 (2 parts), pd10 and the four Paper 1 feature notebooks.
- This is the single planned analysis of R3, R4 and R6.

## 2026-12-24 23:33 PST: pd11 finished; results of R6, R4 and R3
Run once, successful, 747.0 s. Kaggle log hash 9211dcd8c44a2515 (56,729 characters, blank lines removed). The full log and the 12 output tables are on Kaggle and still have to be saved here. Units below: percentage points of mean arteriolar width per decade of age, unless stated.

**R6 set:** 1,160 images, 1,031 patients (held-out 720/615, Paper 1 440/416) after excluding 5 originals graded reject. Usable arteriolar pairs 1,159 (S880) and 1,158 (S18). Main setting: 10% reduced copies, achieved age gap 25.2 years. Reference coefficient -1.36 to -1.39 (S880 set) and -1.34 to -1.37 (S18 set).

**H4 (primary), bias [98.75% CI]:**
| | S880 | S18 |
|---|---|---|
| (a) no correction | +6.469 [5.816, 7.295] fails | +7.691 [6.911, 8.672] fails |
| (b) disc normalisation | -0.310 [-0.355, -0.275] works | -0.889 [-1.016, -0.791] fails |
| (c) division by image size | -0.152 [-0.182, -0.129] works | -0.572 [-0.667, -0.501] fails |
| (d) size-adjusted | +0.172 [0.088, 0.287] works | +0.200 [0.105, 0.321] works |
| (e) common resolution | -0.059 [-0.124, 0.005] works | -0.014 [-0.150, 0.120] works |
- The predictions of the protocol held: all four work at S880; (b) and (c) fail at S18.
- (c) at S18 is close to the limit (upper bound -0.501). It is inconclusive in the held-out images alone (-0.532 [-0.651, -0.440]) and without the implausible-value rule (-0.570 [-0.667, -0.497]). All other classes are the same in held-out images only, in copies that are not graded reject, and without the rule.
- Margin +/-0.25: at S880 (b) fails, (d) is inconclusive, (c) and (e) work; at S18 (b) and (c) fail, (d) is inconclusive, (e) works. Margin +/-1.0: everything works except (a), and (b) at S18, which is inconclusive.
- Pairwise absolute bias (Holm): (e) is lower than every other correction at both sizes; (c) and (d) do not differ at S880 (p 0.53).
- Recommendation rule: (d) and (e) work at both sizes and in all 16 other settings; the tie is broken by the narrower interval, 0.199 for (e) against 0.208 for (d), so (e) is recommended by the rule, by a small margin.
- Source of the bias without correction: S880 scale part 6.523, segmentation part -0.054; S18 scale part 7.815, segmentation part -0.124.
- Without correction the sign of the age coefficient is reversed (+5.106 and +6.349, both CIs exclude 0). All corrections keep the sign.
- No age gap: every correction has a bias near 0 at every share.
- Secondary biomarkers: VD and FD need no correction in the main setting; uncorrected VD fails at S18 with 25% copies and a 25-year gap (-0.66). (d) is inconclusive for mean and venular width at S18 with 25% copies and a 25-year gap, and for VD at S880 in the same setting.

**Single measurements, arteriolar width, reduced copy against its original:** ICC 0.012 (default), 0.930 (disc), 0.974 (image size) at S880; 0.005, 0.583, 0.724 at S18. Mean difference +1.7% (S880) and +7.3% (S18) after division by image size; +3.5% and +11.0% after disc normalisation.

**Quality:** 2 (S880) and 3 (S18) of 1,160 copies graded reject; missing or implausible width in 4 and 5 (3 in the originals). AVR changed by +1.0% [0.2, 1.8] at S880 and +2.9% [1.9, 4.0] at S18, available pairs 179 and 170.

**R4, false positives at a nominal 5%:** default AU 99.9% (S880) and 100% (S18) with 5% reduced copies in one group. With 50% copies: disc 82.5% and 100%, image size 31.6% and 100%, size-adjusted 4.2% and 4.2%, common resolution 4.5% and 4.8%.

**R3, held-out images:** 1,511 images, 1,310 patients; 951x874 group 84 images, 75 patients (minimum 30: met).
- Age coefficient: default +2.21 [1.47, 2.93]; disc-calibrated -3.78 [-4.28, -3.21]; image size -2.58 [-2.93, -2.19]; common resolution -2.49 [-2.83, -2.11]; size-adjusted -1.15 [-1.48, -0.82]. Without the 951x874 group: -1.38, -1.03, -1.13 and -1.16 (default, disc, image size, adjusted).
- **H3a supported:** default minus calibrated +5.999 [4.880, 7.051]. Paper 1 set: +6.245 [4.994, 7.516].
- **H3b disagrees, as predicted:** calibrated minus size-adjusted -2.633 [-3.117, -2.124]. Paper 1 set: -2.692 [-3.269, -2.096].
- Common resolution also differs from the size-adjusted model in real data: -1.343 [-1.627, -1.064]. Removing the R1 change barely matters (-2.49 against -2.58 in grid units). So most of what remains in the low-resolution group is not explained by resolution. R6 cannot show this difference; it may come from field of view, magnification, or a real difference in young patients.
- Diabetes coefficient of arteriolar width (% of mean): default -11.82 [-14.53, -8.93], disc +9.75 [7.45, 11.78], common resolution +5.17 [3.64, 6.53], size-adjusted +0.30 [-0.86, 1.48].

## 2026-12-25 08:46 PST: pd12 (R2 check) built and launched
- tools/make_pd12.py, notebooks/pd12_r2_check_gpu.ipynb (sha256 85268cfdbb99c2f1, verified before import). Kaggle notebook pd12-r2-check-gpu version 1, private, GPU T4 x2.
- The whole AutoMorph pipeline is run twice on the same GPU on 20 Paper 1 images: once with the default pixel size and once with a resolution file holding the frozen pixel size of each group. The widths of the second run must equal those of the first multiplied by the pixel-size ratio, with a largest relative difference below 1e-6 (protocol Section 6).
- Details the protocol leaves open: 4 images from each of the 5 disc-calibrated groups, random_state 2027; CRAE and CRVE are checked too, and vessel density and fractal dimension must not change.
- Not mock-tested end to end (AutoMorph cannot run on the test machine); the code parses, and the pipeline and feature cells are those of pd02 and pd06.

## 2026-12-25 09:05 PST: pd11 tables saved; Fundus-AVSeg obtained (pd13); pd14 (R5) launched
- results/pd11_v1: the full log as downloaded from Kaggle (52,654 characters, sha256 6fd8eb35c0ebfa81) and the 12 output tables. The main-setting R6 values and the R3 age coefficients in the tables equal those logged above.
- tools/make_pd13.py, notebooks/pd13_avseg_fetch_cpu.ipynb (sha256 f76a7d76b63974ff). Kaggle notebook pd13-avseg-fetch-cpu version 1, private, CPU, ran in 491.4 s. It downloads Fundus-AVSeg from Figshare (doi 10.6084/m9.figshare.27938034; licence shown on the Figshare page: CC BY 4.0) and checks it.
- pd13 output: 212,768,224 bytes, MD5 as published; 100 images and 100 label images with the same names and sizes; 79 images of 1280x1280 and 21 of 2656x1992; 40 normal, 20 glaucoma, 20 DR, 20 AMD; 83 high quality, 17 low quality; 55 left, 45 right eyes. The label images hold exactly five colours, % of pixels: background 91.3291, vein (blue) 4.6127, artery (red) 3.8227, crossing (green) 0.1595, uncertain (white) 0.0760.
- tools/make_pd14.py, tools/mock_test_pd14.py, notebooks/pd14_r5_seg_gpu.ipynb (sha256 b09571285eaa8d6f, verified before import). Kaggle notebook pd14-r5-seg-gpu version 1, private, GPU T4 x2, launched 09:04 PST: 300 inputs, segmentation and features. No R5 outcome has been seen.
- Details the protocol leaves open, fixed before any R5 output:
  - The crop is measured in each image by AutoMorph's own crop code; the factor is 880/crop or 521/crop, at most 1. The original is also written as JPEG quality 95, as the control in R1.
  - The manual reference is taken on the crop of the original. For Dice only, the label is read through the crop that AutoMorph made of each copy, so that a shift of the crop by a pixel is not counted as a segmentation error.
  - Uncertain pixels count for neither vessel type (protocol) but do count as vessel in the whole-vessel mask used for VD and FD.
  - Whole-picture features are computed for every image, whether AutoMorph would call it macula-centred or disc-centred; the code that measures them is the same. No optic disc is needed.
  - The implausible-value bounds come from BRSET, so they are not applied to this dataset. AutoMorph values outside them are only counted.
- Mock test (6 synthetic eyes with drawn vessels): the drawing and an identical segmentation give identical measurements; Dice 1.0; the label mapping equals a plain crop and nearest-neighbour resize; the same drawing seen through the crop of the smaller copies changes a width by at most 1.5% (880 px) and 5.0% (521 px). First run of the test failed because the test machine has a newer numpy without a function AutoMorph needs; Kaggle's version has it, and the notebook now checks for it at the start.

## 2026-12-25 09:07 PST: pd12 finished, R2 check passed
- Kaggle notebook pd12-r2-check-gpu version 1, ran in 1,020.2 s. Full log: results/pd12_v1/pd12_log.txt (sha256 of the rendered text afb8d64d6c88279f).
- 20 images, whole pipeline run twice (default and calibrated pixel size). Largest relative difference between the calibrated widths and the default widths multiplied by the pixel-size ratio: 4.77e-15 (limit 1e-6). **Passed.**
- Mean, arteriolar and venular width: 20 pairs each; CRAE 8 pairs, CRVE 9 pairs. Vessel density and fractal dimension: difference 0. Vessel, artery and vein, and optic disc masks identical in 20 of 20 images.
- Consequence (protocol Section 6): the pixel size only multiplies the reported widths, so exact rescaling of the stored features is used for calibration, and no rerun of the features is needed.

## 2026-12-25 09:11 PST: saved outputs verified
- results/pd11_v1: all 12 tables and the log are byte-identical to the files downloaded from Kaggle.
- results/pd13_v1/pd13_log.txt: full pd13 log (sha256 faaa55bb0594d406).

## 2026-12-25 10:19 PST: pd14 finished (R5 segmentation and features); pd15 (R5 analysis) launched
- Kaggle notebook pd14-r5-seg-gpu version 1 ran in 2,076.4 s (log as rendered on Kaggle: 4,255 characters, sha256 ac3f3f000b79cc44; outputs kept on Kaggle).
- 300 of 300 inputs segmented, none missing; 400 rows of features (three sizes and the manual tracing, 100 each), no missing value. Crop diameter of the originals 1,268 to 2,098 px, median 1,278; every image is reduced at both small sizes (median crop 880 and 522 px).
- Checks: the crop used for the labels equals AutoMorph's crop in every image; the skeletons made here equal AutoMorph's own in 300 of 300 images for all three masks.
- AutoMorph's own disc step would have left out 5 to 6 images at each size as not macula-centred; measuring the whole picture directly keeps all 100.
- Manual vessel pixels: artery 44.087%, vein 53.197%, crossing 1.840%, uncertain 0.877%. Uncertain share per image: mean 0.774%, maximum 4.479%.
- tools/make_pd15.py, tools/mock_test_pd15.py, notebooks/pd15_r5_analysis_cpu.ipynb (sha256 6fc094626a6966ef, verified before import). Kaggle notebook pd15-r5-analysis-cpu version 1, private, no accelerator. Mock test on planted data passed: mean differences, limits and ICC equal an independent calculation.
- Reported in addition to the protocol, descriptive: slope of the difference on the mean, change in mean absolute difference and in ICC, ICC of each copy with its own original, Dice of the whole vessel mask.

## 2026-12-25 10:20 PST: pd15 finished, R5 results (agreement with manual tracing)
- Kaggle notebook pd15-r5-analysis-cpu version 1, no error (log as rendered on Kaggle: 20,917 characters, sha256 3347b921d018bf6b; tables and per-image values kept on Kaggle in pd15_outputs). numpy 2.1.3, pandas 2.3.3. 100 images, 95% CIs from 2,000 image resamples.

**AutoMorph minus manual tracing, widths in grid units:**

| Biomarker | Size | Manual mean | ICC(2,1) | Mean difference | % of manual | Limits of agreement |
|---|---|---|---|---|---|---|
| Arteriolar width | original | 5.241 | 0.386 [0.273, 0.489] | -0.367 [-0.458, -0.279] | -6.99 [-8.62, -5.40] | -1.298 to 0.566 |
| Arteriolar width | 880 px | 5.241 | 0.390 [0.264, 0.503] | -0.292 [-0.386, -0.198] | -5.56 [-7.28, -3.82] | -1.258 to 0.675 |
| Arteriolar width | 521 px | 5.241 | 0.379 [0.224, 0.520] | +0.007 [-0.095, 0.106] | +0.12 [-1.80, 2.04] | -1.011 to 1.024 |
| Venular width | original | 5.436 | 0.514 [0.363, 0.628] | -0.166 [-0.242, -0.090] | -3.05 [-4.40, -1.67] | -0.954 to 0.623 |
| Venular width | 880 px | 5.436 | 0.514 [0.356, 0.637] | -0.105 [-0.182, -0.027] | -1.93 [-3.32, -0.50] | -0.916 to 0.707 |
| Venular width | 521 px | 5.436 | 0.405 [0.238, 0.558] | +0.199 [0.116, 0.281] | +3.66 [2.11, 5.24] | -0.655 to 1.052 |
| Vessel density | original | 0.09468 | 0.430 [0.332, 0.515] | -0.0118 [-0.0127, -0.0109] | -12.45 [-13.36, -11.54] | -0.0207 to -0.0029 |
| Vessel density | 880 px | 0.09468 | 0.455 [0.354, 0.540] | -0.0111 [-0.0120, -0.0102] | -11.75 [-12.70, -10.79] | -0.0203 to -0.0020 |
| Vessel density | 521 px | 0.09468 | 0.634 [0.529, 0.715] | -0.0071 [-0.0081, -0.0061] | -7.49 [-8.53, -6.44] | -0.0170 to 0.0028 |
| Fractal dimension | original | 1.548 | 0.590 [0.517, 0.652] | -0.0195 [-0.0218, -0.0173] | -1.26 [-1.41, -1.12] | -0.0416 to 0.0026 |
| Fractal dimension | 880 px | 1.548 | 0.562 [0.487, 0.625] | -0.0207 [-0.0230, -0.0184] | -1.34 [-1.49, -1.19] | -0.0435 to 0.0021 |
| Fractal dimension | 521 px | 1.548 | 0.470 [0.396, 0.534] | -0.0264 [-0.0287, -0.0242] | -1.71 [-1.86, -1.56] | -0.0489 to -0.0040 |

**Change in the mean difference from the original size, % of the manual mean, and ICC of the copy with its own original:**

| Biomarker | 880 px | ICC | 521 px | ICC |
|---|---|---|---|---|
| Arteriolar width | +1.43 [1.22, 1.64] | 0.974 | +7.12 [6.55, 7.68] | 0.653 |
| Venular width | +1.12 [0.93, 1.33] | 0.980 | +6.70 [6.27, 7.18] | 0.670 |
| Vessel density | +0.70 [0.60, 0.80] | 0.996 | +4.96 [4.64, 5.30] | 0.869 |
| Fractal dimension | -0.08 [-0.10, -0.05] | 0.994 | -0.45 [-0.50, -0.39] | 0.937 |

**Dice, original / 880 px / 521 px:** arteries 0.782 / 0.776 / 0.763 (change at 521 px -0.019 [-0.021, -0.017]); veins 0.803 / 0.797 / 0.785 (-0.019 [-0.021, -0.017]); all vessels 0.883 / 0.874 / 0.858 (-0.026 [-0.028, -0.024]).

**Descriptive.** By image size, arteriolar width at original / 880 / 521 px, % of manual: 1280x1280 (79 images) -9.5 / -8.3 / -2.9; 2656x1992 (21 images) +3.9 / +6.1 / +13.1. Venular: -5.5 / -4.5 / +0.8 and +7.2 / +8.8 / +15.7. By quality label, arteriolar: high (83) -7.5 / -6.1 / -0.2; low (17) -4.5 / -2.7 / +1.9. AutoMorph graded no image reject at any size.

**Reading.**
- Lower resolution makes AutoMorph widths larger here as in R1 (R1: about 1 to 2% at S880 and 7 to 10% at S18), in another dataset with other cameras. The direction for VD (up) and FD (down) is also that of R1.
- The mean difference from the tracing is near zero at 521 px only because two errors cancel: AutoMorph measures narrower arterioles than the tracing in these images at the original size, and the loss of resolution widens them. Individual agreement does not improve (ICC 0.386 and 0.379), Dice falls, and in the 2656x1992 images, where AutoMorph starts above the tracing, the difference grows from +3.9% to +13.1%. This must not be written as better accuracy at low resolution. The same holds for VD, where ICC rises because the starting value is too low.
- Agreement of AutoMorph widths with the tracing is limited at every size, also the original (ICC 0.39 and 0.51). The paper must say so.
- Limits: the manual tracing is a reference, not a physical width; its mean width in grid units differs between the two image sizes (arteriolar 5.375 and 4.738), which may reflect how vessels were traced at each pixel size or real differences. One tracing per image is available, so its own error cannot be measured here.

## 2026-12-25 10:23 PST: pd15 files saved
- full log in results/pd15_v1/pd15_r5_log.txt (20,919 characters, sha256 ac90815e1e50ee62; the hash above was taken while Kaggle was still closing the run).

## 2026-12-26 12:14 PST: pd16 launched (Table 1 counts)
- tools/make_pd16.py, notebooks/pd16_table1_counts_cpu.ipynb (sha256 1426d47d476a081b, verified in the browser before import). Copy of pd11-main-analysis-cpu for its inputs. Private, CPU. Prints group totals only; cells under 10 are masked. No vessel result is read. Tested on invented data first.

## 2026-12-26 12:21 PST: pd16 results
- pd16-table1-counts-cpu version 1 (59.2 s, counts) and version 2 (74.7 s, rounded percentages, notebook sha256 9136e1d3f622c4a7). Log: results/pd16_v2/pd16_v2_log.txt. Set sizes equal pd11 (1,511, 1,212 and 1,160 images).
- **New information on the 951 x 874 group:** more than 88% of its unseen images come from patients with diabetes (27% in each other large group); any retinopathy 20% against 7 to 9%; mean age 22.8. The same holds in the previously seen set. Image size, age and diabetes cannot be separated in this group. This explains why the diabetes coefficient also changes with the unit. The controlled experiment is not affected, because it uses one image group and its own full-resolution reference.
- The 17 complete images excluded in R3 were all graded unusable. Hypertension status is missing in all 1,443 incomplete images, age in 948.
