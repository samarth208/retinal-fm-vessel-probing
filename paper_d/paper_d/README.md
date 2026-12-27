# Image resolution and AutoMorph retinal vessel measurements

Code, logs and aggregate results. The protocol was published before any image was made or processed: `preregistration.md`. Version 1 is commit cd56e9b; later changes are only in Section 17 (Amendments), which also lists what was planned but not analyzed.

- `experiment_log.md`: every run, check, result and decision, in order.
- `tools/make_*.py` build the notebooks in `notebooks/`; `tools/mock_test_*.py` test them on invented data with known answers.
- `results/`: notebook logs and result tables.

| Notebooks | Content |
|---|---|
| pd00, pd01 | Counts; frozen scales, margins and image lists |
| pd02 to pd05 | AutoMorph segmentation (GPU) |
| pd06 to pd09 | AutoMorph features (CPU) |
| pd10 | R1: effect of resolution on single measurements |
| pd11 | R3, R4, R6: associations and corrections |
| pd12 | R2: check that the pixel size only rescales widths |
| pd13 to pd15 | R5: agreement with manual tracing (Fundus-AVSeg) |
| pd16 | Group counts for Table 1 |

AutoMorph: commit 9a953e5edfa419b454e9fb7b06235eb413828d05.

**Data.** BRSET is available from PhysioNet under a data use agreement. No BRSET image, image identifier or single-image value is included; five identifiers were removed from the pd00 code, and results and counts for groups of fewer than 10 images or patients were masked in the pd00, pd01 and pd04 logs. The hashes in the log refer to the files as run. Fundus-AVSeg (doi 10.6084/m9.figshare.27938034) is CC BY 4.0; `results/pd15_v1/pd15_r5_per_image.csv` holds measurements of its images.
