# Paper C: final sentence-level audit (doc revision 342)

Audit of the manuscript and supplementary materials, read as a finished article from the start, plus every point in the external review of revision 340. Nothing here has been applied yet.

**Codes.**
- **F**: factual error or claim inconsistent with the logs, tables or supplement.
- **Q**: scientific or statistical qualification missing or imprecise.
- **G**: grammar, ambiguity or unclear reference.
- **S**: style or readability (subjective; can be declined).
- **T**: transition between paragraphs or sections.
- **C**: consistency between the manuscript and the supplement.
- **X**: layout and formatting.

**Checks behind this audit.**
- **SD terminology:** the "between-person SD" was checked in the code (`make_pc01.py`, line 57: `SDB[k] = y.std()` over all 2,425 analysis images). It is an SD across images, not across patients; the number of patients among the 2,425 is not in any log.
- **Analysis set:** the code (`ana = main[~main.image_id.isin(reject) ...]`) shows that the 2,425 originals also exclude images graded reject by AutoMorph. The main text does not say so.
- **Sensitivity coefficient:** the −0.042 per SD of RPS (−0.057 to −0.028) appears only in `results/pc10_v1/pc10_v1_log_clean.txt` (row 95), not in Table 6, Figure 5 or the supplement.
- **proj_E:** the VD and FD error associations with proj_E have CIs including 0 (`pc10` rows 85 and 88).
- **Standardised rejection ratios:** both (3.57 and 2.9) are highest-tertile over lowest-tertile probabilities (0.385/0.108; 0.313/0.106).
- **Injety et al. [3]:** the "strongest influence" sentence was checked against the abstract on PubMed: "ethnicity, followed by sex, exerted the strongest influence on vascular morphometrics" (doi:10.1016/j.xops.2026.101221).
- **Earlier claimed fix:** in my revision 340 report I said the Conclusions now read "AutoMorph's quality grader rejected". They still say "AutoMorph … rejected". That claim was wrong; the fix is item 63.

---

## 1. Abstract

| # | Code | Current | Proposed | Why |
|---|---|---|---|---|
| 1 | S | "Automated retinal vascular biomarkers are compared across people whose fundus pigmentation differs." | "Automated retinal vascular biomarkers are used to compare populations with different fundus pigmentation." | The current opening is passive and awkward. |
| 2 | G | "We asked how much of such differences comes from measurement rather than biology, and whether it can change clinical conclusions." | "We asked how much of the resulting differences reflects measurement rather than biology and whether it changes clinical conclusions." | "such differences" could mean pigmentation differences. |
| 3 | S | "…to match the colour difference…" | "…matching the colour difference…" | Word count only (needed to stay at or under 200). |
| 4 | Q | "Vessel density, fractal dimension and mean width stayed within repeatability margins. Arteriolar and venular widths fell by 0.22 and 0.32 between-person standard deviations; darkening narrowed them and hue widened them." | "Under the primary contrasts, vessel density, fractal dimension and mean width stayed within repeatability margins, whereas arteriolar and venular widths fell by 0.22 and 0.32 between-image standard deviations; darkening narrowed and hue widened them." | VD and FD were inconclusive under the melanin model (Table 3), so the robustness statement must name the primary contrasts. The SD is across images (see checks above). |
| 5 | Q | "In 2,425 originals, natural lightness associations were far smaller than predicted." | "In 2,425 original images, natural lightness associations were far smaller than recolouring predicted." | "Predicted" by what? "originals" is internal shorthand. |
| 6 | Q | "Post hoc, 63 low-resolution images drove…" | "Post hoc, 63 low-resolution images mainly drove…" | The Results say "driven mainly". |
| 7 | G | "Without them, under a hue-only correction scenario, the arteriolar age association attenuated by 29% and the unadjusted arteriolar difference between the most and least pigmented thirds fell by two-thirds; sex, diabetes and camera results held." | "After excluding them, a hue-only correction scenario attenuated the arteriolar age association by 29% and the unadjusted arteriolar difference between these thirds by two-thirds; sex, diabetes and camera conclusions were unchanged." | "Without them" is a weak transition; "results held" is vague; the sentence was too long. |
| 8 | G/Q | "…by 26%, more in more pigmented fundi, and rejected 42% of the most pigmented third…" | "…by 26%, increasingly with pigmentation, and its quality grader rejected 42% of the most pigmented third…" | "more in more" repeats a word. The grader, not the segmentation, rejects images. RPS is not defined in the abstract, so "pigmented" is kept here. |

Full proposed abstract with items 1 to 8 applied (200 words, counted with code; the closing sentence is unchanged):

> Automated retinal vascular biomarkers are used to compare populations with different fundus pigmentation. We asked how much of the resulting differences reflects measurement rather than biology and whether it changes clinical conclusions. In a pre-registered study, we recoloured 300 BRSET photographs, matching the colour difference between the most and least pigmented thirds, with vessels unchanged, and re-ran AutoMorph. Under the primary contrasts, vessel density, fractal dimension and mean width stayed within repeatability margins, whereas arteriolar and venular widths fell by 0.22 and 0.32 between-image standard deviations; darkening narrowed and hue widened them. In 2,425 original images, natural lightness associations were far smaller than recolouring predicted. Post hoc, 63 low-resolution images mainly drove the age and diabetes associations. After excluding them, a hue-only correction scenario attenuated the arteriolar age association by 29% and the unadjusted arteriolar difference between these thirds by two-thirds; sex, diabetes and camera conclusions were unchanged. In 800 manually traced FIVES images, AutoMorph underestimated vessel density by 26%, increasingly with pigmentation, and its quality grader rejected 42% of the most pigmented third against 10% of the others (not pre-registered), a gap that persisted after disease standardisation. Validation should test natural variation and report exclusions and resolution by subgroup.

## 2. Introduction

| # | Code | Current | Proposed | Why |
|---|---|---|---|---|
| 10 | F | "Retinal vessels are the only part of the systemic microcirculation that can be photographed directly." | "Retinal vessels can be photographed non-invasively, giving a direct view of the systemic microcirculation." | "Only" is false (nailfold and conjunctival capillaries are imaged directly) and is not cited. |
| 11 | G | "…explained mainly by darker iris colour, which the authors proposed as a possible measurement error needing confirmation [5]." | "…explained mainly by darker iris colour, and the authors proposed pigmentation as a possible source of measurement error that needed confirmation [5]." | "which" makes the iris colour itself the error. |
| 12 | S | "Whether the colour difference linked to pigmentation affects deep-learning vessel biomarkers, and which ones, remains unclear." | "It remains unclear which deep-learning vessel biomarkers are sensitive to pigmentation-associated colour differences." | The reviewer's wording, shortened. It keeps the gap without claiming a first. |
| 13 | S | "We found no study that asks whether…" | "We found no previous study examining whether…" | Tense. |
| 14 | G | "…in the Fundus Image Vessel Segmentation dataset (FIVES) (C)." | "…(FIVES; C)." | Double parentheses. |
| 15 | S | "From AutoMorph's released code we predicted in advance that…" | "AutoMorph's released code informed our pre-registered prediction that…" | The reviewer's wording; "pre-registered" is accurate (H-bin, H-AV). |
| n/a | keep | "with every vessel pixel fixed" | keep | I disagree with the reviewer's "vascular geometry held fixed": the pixel-level statement is more precise and is what was done. |

## 3. Methods

| # | Code | Location | Current | Proposed | Why |
|---|---|---|---|---|---|
| 16 | F | 2.2 | "The analysis set, fixed before this study, was the 2,425 originals with macula-centred AutoMorph features among the first 2,500…" | "…was the 2,425 originals not graded reject by AutoMorph and with macula-centred features among the first 2,500…" | The code excludes AutoMorph rejects; this matters for interpreting the quality-gating finding. |
| 17 | S | 2.2 | "the first 50 formed the pilot." | "the first 50 images formed the pilot sample." | |
| 18 | F/Q | 2.3, 3.1, 3.2, 4.1 (9 uses) | "between-person SD" | "between-image SD"; at first use: "the SD across the 2,425 original images (between-image SD)" | Computed over images, not patients (see checks above). |
| 19 | S | 2.3 | "The binary network standardises each colour channel of each image…" | "In AutoMorph's code, the binary network standardises…" | Says where the prediction came from. |
| 20 | C | 2.3 | "The A/V networks instead multiply each channel by its standard deviation…" | "The A/V networks instead multiply each mean-centred channel by its standard deviation…" | Matches the S3.2 equation and limitation 1. |
| 21 | Q | 2.4 | "(SD 12.18; higher = darker)" | "(SD 12.18; higher scores indicate a darker background)" | |
| 22 | Q | 2.4 | "(proj_E, the log background colour with the channel mean removed, projected onto E…)" | "(proj_E, the log mean linear background colour with the channel mean removed, projected onto E…)" | The exact definition was shortened in the length pass. |
| 23 | S | 2.5 | "Each of the 300 images received the control and eight recoloured copies…" | "Each of the 300 images yielded one control and eight recoloured copies…" | |
| 24 | Q | 2.6 | "The colour bias of each of the 2,425 originals was then:" | "The predicted colour-associated bias of each original was then:" | Separates the scenario-based quantity from a measured error. |
| 25 | S | 2.6 | "RPS tertiles (L* tertiles, secondary) were compared as differences in means without covariate adjustment." | "Mean biomarker differences between RPS tertiles (L* tertiles, secondary) were compared without covariate adjustment." | |
| 26 | Q | 2.6 | "Because the transfer check (Section 3.2) did not support full transfer of the lightness sensitivity to natural lightness differences, the lightness part…" | "Because the observed cross-sectional lightness associations were much smaller than the experimental sensitivity predicted (Section 3.2), the lightness part…" | The check compares slopes; it does not identify true transfer. |
| 27 | G | 2.6 | "Association models were refitted…; this identified 63 originals" | "…in AutoMorph and standardised-grid units. These analyses identified 63 originals" | The subgroup came from the scale and disc checks, not from the refit. |
| 28 | Q | 2.6 | "…a ratio of 0.90 to 1.10 to the largest Canon group fixed in advance as the same field of view." | "…a ratio of 0.90 to 1.10 relative to the largest Canon group fixed in advance as indicating a similar field of view." | The disc ratio indicates rather than establishes field of view. |
| 29 | F | 2.8 | "Section S3 lists all eight deviations from the protocol; those not described above were…" | "…the main ones not described above were…" | Three other deviations (two processing fixes and trivial clustering) are listed only in S3.7. |
| 31 | F | 2.1 and Data Availability | "is public, with all amendments, in the project repository"; "are publicly available at https://github.com/…" | Your decision: (a) make the repository public at submission (after the commit-history scan) and keep the wording; or (b) "will be made publicly available on acceptance". | The repository is private, so the current wording is false today. |

## 4. Results

| # | Code | Location | Current | Proposed | Why |
|---|---|---|---|---|---|
| 32 | S | 3.1 | "The recolouring reproduced its targets in every channel." | "The recolouring achieved the intended change in every channel." | |
| 33 | Q | 3.1 | "E10 darkened the median background close to the observed tertile difference of −12.1 L* (Section S4)" | "E10 darkened the median background by 10.4 to 10.7 L*, close to the observed tertile difference of 12.1 (Section S4)" | "Close to" needs the number it is compared with (cut in the length pass). |
| 34 | S | 3.1 | "All 2,400 recoloured copies produced features." | "Features were extracted from all 2,400 recoloured copies." | |
| 35 | Q | 3.1 | "Under E10, mean changes were 0.47 m_rep or less" | "Under E10, absolute mean changes were at most 0.47 m_rep" | The changes were both negative and positive. |
| 36 | Q | 3.1 | "…and noise alone (NE) changed nothing (+0.04 and −0.02 AU)." | "…and noise alone (NE) left them within repeatability margins (+0.04 and −0.02 AU)." | |
| 37 | S | 3.1 | "A/V narrowing grew with dose (Table S4)." | "A/V narrowing increased with the strength of the colour change (Table S4)." | |
| 38 | Q | 3.1 | "crop scale differed between copies and controls by about 0.1% or less" | "the mean crop scale of copies differed from that of controls by about 0.1% or less" | Individual copies differed in 43–78% of cases (S4.1). |
| 39 | T | 3.2 opening | "The pre-registered analysis of all 2,425 originals is reported first, followed by the post hoc width-scale analyses." | "We next asked whether the colour sensitivities measured in experiment B could change associations with clinical covariates. The pre-registered analysis of all 2,425 originals is reported first, followed by the post hoc analyses." | Gives the reason for moving from B to G. The transfer-adjusted analysis is also post hoc and comes first. |
| 40 | Q | 3.2 | "…implied a colour bias with an SD of 0.40 and 0.45 between-person SD…" | "…implied a predicted colour-associated bias with an SD of 0.40 and 0.45 between-image SD…" | |
| 41 | S/G | 3.2 | "Under the pre-registered full transfer, four A/V associations lost CI exclusion of 0 (Table 4):" | "For the A/V widths, four associations no longer had CIs excluding 0 under the pre-registered full transfer (Table 4):" | Two sentences in a row begin "Under full transfer"; "lost CI exclusion of 0" is jargon. |
| 42 | S | 3.2 | "The lightness sensitivity predicts that…" | "The experimental lightness sensitivity predicted that…" | Tense, and says which sensitivity. |
| 43 | S | 3.2 | "…the age association lost CI exclusion of 0 only at λ of 0.45 to 0.50 (venular) and 0.95 to 1.00 (arteriolar), above the empirical intervals" | "…the CI of the age coefficient first included 0 at λ of 0.45 to 0.50 (venular) and 0.95 to 1.00 (arteriolar), above the upper limits of the empirical intervals" | |
| 44 | Q | 3.2 | "In the RPS tertiles, the A/V widths did not differ without correction (…) or at the empirically informed λ." | "In the RPS tertiles, neither A/V difference had a CI excluding 0 without correction (…) or at the empirically informed λ." | An interval that includes 0 is not evidence of no difference. The same applies in the subgroup paragraph: "Venular width did not differ (+0.52, −0.88 to 1.87)" should become "The venular difference had a CI including 0 (+0.52, −0.88 to 1.87)". |
| 45 | T | 3.2, width-scale paragraph | "Scale_resolution was set by image size rather than by camera (Table S7)." | "Checking the width unit, we found that Scale_resolution was set by image size rather than by camera (Table S7)." | Leads into the post hoc discovery. |
| 46 | Q | 3.2 | "…so AutoMorph reported their widths about three times smaller, whereas their relative disc diameter was 0.872 times the reference, outside the pre-specified band." | "…so for the same standardised-grid width AutoMorph would report a width about three times smaller, whereas their relative disc diameter differed from the reference by only 13% (ratio 0.872, outside the pre-specified band)." | States the scaling as a consequence and makes the contrast explicit. |
| 47 | Q | 3.2 | "…excluding the 63 images or adjusting for image size made the two units agree (Table S8)." | "…excluding the 63 images or adjusting for image size made the directions agree (Table S8)." | The values differ by construction; only the signs agree. |
| 48 | S | 3.2 | "Full transfer moved the coefficients the other way and created a venular age association…" | "Full transfer shifted both age coefficients further in the negative direction and created a venular age association…" | Checked against Table 5: arteriolar −0.76 to −1.45; venular −0.08 to −1.09. |
| 49 | T | 3.3 opening | "With an RPS SD of 12.32 (threshold 6.09), experiment C was confirmatory." | "Finally, we tested whether appearance-associated errors were detectable against manual vessel tracings in naturally varying images. With an RPS SD of 12.32 (threshold 6.09), experiment C was confirmatory." | |
| 50 | S | 3.3 | "AutoMorph was precise but missed vessels." | "AutoMorph's segmentation had high precision but lower sensitivity." | |
| 51 | G | 3.3 | "Both biases exceed 13 times the BRSET repeatability margin" | "Both biases exceeded 13 times the BRSET repeatability margin" | Tense. |
| 52 | Q | 3.3 heading | "Error was larger with greater pigmentation and darkness." | "Underestimation increased with RPS and darkness." | The errors are negative, so "larger" is ambiguous. |
| 53 | C/F | 3.3 | "…and sensitivity by −0.042 (Table 6, Figure 5b)." | "…and sensitivity by −0.042 (−0.057 to −0.028; Section S4)", keeping (Table 6, Figure 5b) for the other two; add the value to S4.3 | Neither Table 6 nor Figure 5 shows sensitivity, and its CI was not reported anywhere. |
| 54 | Q | 3.3 | "The errors were not associated with proj_E." | "VD and FD errors showed no clear association with proj_E (CIs including 0)." | Checked in the pc10 log. |
| 55 | F/G | 3.3 | "Without rejected images (n = 637), the VD-error association kept 77% of its size, whereas FD error kept 19% and Dice 16%, with a CI including 0 (Table 6)." | "Without images graded reject (n = 637), the VD-error association retained 77% of its magnitude, whereas the FD-error association retained 19% and the Dice association 16%, with only the Dice CI including 0 (Table 6)." | The FD CI still excludes 0 (Table 6). |
| 56 | Q | 3.3 | "Post hoc, the link between pigmentation and rejection was not explained by disease category (Figure 5c):" | "Post hoc, the association between RPS and rejection persisted after adjustment for disease category (Figure 5c):" | Adjustment does not show that disease plays no role. |

## 5. Discussion and Conclusions

| # | Code | Location | Current | Proposed | Why |
|---|---|---|---|---|---|
| 57 | Q | 4.1 | "…by 0.22 and 0.32 between-person SD (darkening narrowed and hue widened them) but left binary-vessel biomarkers within repeatability margins." | "…by 0.22 and 0.32 between-image SD (darkening narrowed and hue widened them) but, under the primary contrasts, left binary-vessel biomarkers within repeatability margins." | Same reason as item 4. |
| 58 | F | 4.1 | "quality grading rejected the most pigmented images 2.9 to 3.6 times as often as the others after standardising for disease category" | "…rejected the highest-RPS third of images 2.9 to 3.6 times as often as the lowest-RPS third after standardising for disease category" | Both standardised ratios use the lowest tertile as the denominator. |
| 59 | Q | L1 | "The effect sizes apply to AutoMorph. … Other pipelines can be checked for these dependencies." | "The estimated effect sizes are specific to AutoMorph. … Other pipelines should be checked for the same normalisation and width-calibration dependencies." | |
| 60 | S | L2 | "The pigmentation direction was therefore measured from the data, the melanin model was reported, and transfer to natural variation was estimated from predicted and observed slopes, which does not identify the natural measurement error itself." | "The pigmentation direction was therefore measured from the data, and the melanin model was reported. Transfer to natural variation was estimated by comparing predicted with observed slopes, a comparison that does not identify the natural measurement error itself." | Three mitigations in one sentence. |
| 61 | S | L4 | "the null noise-only result is not read as proof that real low-light noise is harmless." | "the null noise-only result does not show that real low-light noise is harmless." | |
| 62 | Q/S | L5 | "…which a biological difference could offset or add to. Post hoc plans were logged before they were run, the subgroup was confirmed by a pre-specified disc check, …" | "…which biological differences could offset or reinforce. Post hoc plans were logged before they were run, a disc check with a band fixed in advance showed that the subgroup's threefold width-scale difference far exceeded its field-of-view difference, …" | The disc check supports a scale artefact; it does not confirm a physical field of view. |
| 64 | Q | L8 | "appearance was measured independently of AutoMorph's segmentation" | "independently of AutoMorph's vessel segmentation" | The AutoMorph disc mask was used (S3.6); the word was lost in the length pass. |
| 65 | S | 4.3 | "Transferability was assessed against cross-sectional slopes. All analyses were mock-tested and logged." | "Transfer to natural variation was checked against cross-sectional slopes. Every analysis was first run on synthetic data with known answers, and every run's output was logged." | |
| 66 | G | 4.4 | "Rochtchina et al. found wider calibres in children with darker irises, using different software [5]. Our results support this concern…" | "Rochtchina et al. found wider calibres in children with darker irises, with software other than AutoMorph, and raised measurement error as a possible cause [5]. Our results support this concern…" | "This concern" has nothing to refer back to. |
| 67 | S | 4.4 | "Differences in AutoMorph A/V widths between groups that differ in pigmentation, such as ethnic groups in UK Biobank [3], therefore need this sensitivity checked before they are read as biology." | "Comparisons of AutoMorph A/V widths between populations that differ in pigmentation, such as ethnic groups in UK Biobank [3], should therefore assess appearance sensitivity before attributing differences to vascular biology." | The reviewer's wording, with the citation kept. |
| 68 | G | 4.4 | "our results add colour sensitivity with anatomy fixed and rejections concentrated in more pigmented eyes." | "our results add that A/V widths respond to fundus colour with anatomy fixed and that rejections concentrate in higher-RPS images." | Ungrammatical after the length pass. |
| 69 | Q | 4.4 | "so vessel maps carry appearance information." | "so vessel maps carry appearance information that is not part of the anatomy." | |
| 70 | Q | 4.5 | "Studies using binary-vessel biomarkers should expect more underestimation in darker images…" | "Studies using AutoMorph binary-vessel biomarkers should expect, as in FIVES, more underestimation in darker images…" | Scope. |
| 71 | G | 4.5 | "Because recolouring showed…, whereas manual tracings in FIVES showed…, perturbation-based corrections should…" | "Recolouring revealed the gain and hue sensitivity of A/V widths, but only the comparison with manual tracings revealed the appearance-associated underestimation of vessel density and fractal dimension; perturbation-based corrections should therefore be checked against natural variation before use." | The current sentence does not parse. |
| 63 | F | Conclusions | "AutoMorph missed more vessel pixels in darker, higher-RPS images and rejected 42%…" | "…and its quality grader rejected 42%…" | Not fixed last time, although I said it was. |
| 72 | S | Conclusions | "Natural lightness associations were much smaller than predicted." | "Natural lightness associations were much smaller than recolouring predicted." | |

## 6. Supplement

| # | Code | Location | Current | Proposed | Why |
|---|---|---|---|---|---|
| 73 | C/F | Table S1, Amendment 3 | "No AutoMorph vessel feature of any study image." | "No AutoMorph vessel feature of any recoloured or pilot copy; features of the original images existed from earlier work but had not been examined against fundus appearance." | Contradicts Section 2.1. |
| 74 | C/F | Table S1, Amendment 4 | "No vessel feature of any study image existed." | "No vessel feature of any recoloured copy existed." | Same contradiction. |
| 75 | F | S3.2 | "…before networks with fixed batch-normalisation statistics." | "…before layers with fixed batch-normalisation statistics." | Matches 2.3. |
| 76 | C | S3.2 | "multiply each channel by its standard deviation" | "multiply each mean-centred channel by its standard deviation" | Matches the equation. |
| 77 | F/Q | S2.4, S2.5, S3.3 | "between-person SD" (6 uses) | "between-image SD" | Item 18. |
| 78 | G | S4.2 | "No binary-vessel conclusion changed: none of the camera coefficients had a 95% CI excluding 0…" | "…none of the binary-vessel camera coefficients had a 95% CI excluding 0…" | Ambiguous otherwise. |
| 79 | S | S4.2 | "In standardised-grid units the subgroup pushed the age and diabetes coefficients the other way from AutoMorph units." | "In standardised-grid units the subgroup shifted the age and diabetes coefficients in the opposite direction to AutoMorph units." | Informal. |
| 80 | C | S4.3 | (sensitivity per SD of RPS missing) | Add "Per SD of RPS, segmentation sensitivity changed by −0.042 (−0.057 to −0.028)." | Item 53. |

## 7. Terminology (applied together with the items above)

| Term | Rule |
|---|---|
| between-person SD | Becomes "between-image SD" (items 18 and 77). |
| "pigmented thirds/eyes" in the Results and Discussion | Use "highest-RPS / lowest-RPS third" or "higher-RPS images" where the RPS score is meant. The Introduction and the abstract keep "pigmentation" for the concept (RPS is not defined in the abstract). |
| colour bias | "predicted colour-associated bias" |
| "lost CI exclusion of 0" | "no longer had a CI excluding 0" |
| rejected images/eyes | "images graded reject" |
| resolution / image size / pixel size | Already distinct in 2.3 and S3.3; no change. |
| experiment B/G/C | Lower case in running text, capital at the start of a sentence and in headings; already consistent. |

## 8. Rendered Bioengineering PDF (LibreOffice render, 18 pages; Word pagination will differ)

| # | Code | Issue | Proposed |
|---|---|---|---|
| 81 | X | Page 1 was nearly empty (the blank MDPI template does the same in LibreOffice). | The build tool now places the left-hand sidebar after the keywords line, so page 1 holds the full front matter in LibreOffice. The Word check is still pending. |
| 82 | X | A figure can separate from its caption, and a table caption from its table. | In the build script, set keep-with-next on figure paragraphs and table captions, and stop table rows from splitting across pages. Both Word and LibreOffice honour these. |
| 83 | X | Tables 2 and 4 split across pages. | The rows-cannot-split setting and the repeated header row (already set) will handle most of this; any remaining split is acceptable at review stage, since MDPI re-typesets on acceptance. |
| 84 | X | The last page holds only two references and the disclaimer. | Leave it; it depends on Word pagination. |

## 9. Points from the external review I would not adopt as written

| Review point | My view |
|---|---|
| "with vascular geometry held fixed" | The pixel-level statement is more precise. |
| "Four A/V associations had confidence intervals that crossed or included zero" | Use "no longer had CIs excluding 0" (item 41), which also says when it happened. |
| "All analyses were tested on synthetic data and logged" | Use item 65, which says what the test was. |
| "higher/lower RPS" everywhere | Only where the RPS score itself is meant (section 7). |

## 10. Decisions needed

1. **Repository wording (item 31):** make the repository public at submission, or say "on acceptance"?
2. **SD naming (items 18 and 77):** rename "between-person SD" to "between-image SD" everywhere?
3. **Scope:** apply all of items 1 to 80 and 82, or only a subset?

**Effect on length:** about +90 words, giving roughly 5,120 words. Most of the increase comes from the two transitions (39, 49) and the restored precision (33, 46, 55, 62, 71). The abstract stays at 200 words.

*Item numbers 9 and 30 were dropped during drafting (merged into item 8, and no change needed); the numbering is otherwise kept so it can be cross-referenced.*
