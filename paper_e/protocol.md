# Reporting of image scale in studies that use software to measure retinal vessel width: protocol for a methodological survey

Version 1, 2026-12-27.

Author: Samarth Mishra, Independent Researcher, Cupertino, California, USA. ORCID 0009-0009-5061-7360.
Reader: the author, alone (Section 8).
Posted: this version was committed to GitHub (folder `paper_e`) before any Part B search. Its commit hash and time are in the repository history and the README.

## 1. Background

Software can measure the width of retinal blood vessels from photographs. The same vessel can give a different width when the photograph has a different number of pixels, comes from a different camera, or is given the wrong pixel size. Lower resolution and compression have been shown to change measured widths (Pauli et al 2012, doi 10.1167/iovs.12-9643; Cunnac et al 2026, doi 10.1038/s41598-026-44196-y). In the author's submitted study, the image sizes in one dataset were enough to reverse the sign of an association between vessel width and age (BPEX-107847, under review). Readers can only judge whether widths are comparable if a paper reports these details.

A 2026 review compared 15 semi-automated and fully automated tools and proposed a framework for standardization (van der Heide et al 2026, doi 10.1016/j.preteyeres.2026.101461). It found that none of the fully automated tools reported how pixels were converted to micrometers. As a minimum it proposed one conversion factor for a group (1800 or 1850 micrometers divided by the group's average optic disc diameter), with a factor for each eye as an option. A study of SIVA measurements found that a constant factor and a factor for each eye gave different venular widths (Schanner et al 2023, doi 10.3389/fmed.2023.1112652). The review assessed tools, not the studies that use them. A 2024 scoping review examined reporting in studies of eye disease classifiers (doi 10.1016/j.xops.2024.100471). In searches on 2026-12-25 to 2026-12-27, no survey was found of how studies that use software-measured vessel widths report image scale. This does not prove that none exists.

## 2. Questions

1. In published studies that report retinal vessel width measured by software on color fundus photographs, how often does the paper give enough information to establish that the widths are comparable across its own images? (Main question.)
2. For studies that report a difference in width between two groups, how unequal would the groups' image sizes need to be to produce that difference if there were no true difference? (Secondary.)

This survey is about reporting. It does not test whether the results of any study are correct. Missing information is not evidence of an error.

## 3. What was already known when this protocol was written

This survey began as one part of an earlier protocol (retinal-fm-vessel-probing, paper_d, Section 11) and was separated from it on 2026-12-26 (Amendment 1). It is therefore **not fully prospective**.

- Studies citing AutoMorph were exported on 2026-12-25: 217 from OpenAlex and 18 from PubMed. 113 of the 217 were kept for further reading after the title step.
- 27 records were provisionally judged eligible, and 8 met the main outcome of the earlier protocol. In the draft extraction form, 21 of 27 records did not report image size.
- 15 full texts had not been reached, 3 records were unresolved, and 5 had been read only by an AI tool.
- No proportion had been calculated.
- The definitions below were written with this knowledge.
- Studies from 2022 onward that the author had read and cited in his earlier papers before posting are listed in `seen_before_posting.md`, which is posted with this protocol. Their eligibility was not judged. If any of them is drawn for Part B, it is kept and flagged, and a sensitivity analysis leaves it out. Any Part B study that also appears in the AutoMorph citation export of 217 records (2026-12-25) is flagged as seen in the same way and left out in the same sensitivity analysis.

For this reason the survey has two parts. The main result comes only from **Part B**, whose studies have not been searched for, screened or read for this survey, except those listed above.

## 4. Design

| | Part A | Part B (main result) |
|---|---|---|
| Studies | used AutoMorph (alone or with other software) | used other software and not AutoMorph |
| Seen before | yes, partly | no, except those in `seen_before_posting.md` or in the AutoMorph citation export of 217 records (flagged; Section 3) |
| Number | all eligible | a random sample of up to 60 eligible studies (seed 2027) |
| Role | descriptive | main outcome |

The limit of 60 is what can be read in the time available. It was not chosen by a power calculation. With 60 studies, a Wilson 95% confidence interval is about 20 to 25 percentage points wide for proportions between 20% and 50%.

## 5. Eligibility

**Include:** original studies in people, in English, first published from 2022-01-01 to the search date, that measured vessels with software on color fundus photographs and report a result for vessel width, CRAE or CRVE. The start date is the year AutoMorph was published, so that Parts A and B cover the same years. Fully automated and semi-automated software are both included and recorded separately. Preprints are included in both parts.

**Exclude:** reviews; protocols without results; studies that only develop a segmentation method; dynamic vessel analysis; widths measured only on OCT, OCT angiography, scanning laser or ultra-widefield images; studies that report only the arteriole to venule ratio; the author's own papers.

**Free full text only.** Only studies whose full text can be read free and lawfully are eligible: in PubMed Central or Europe PMC, on the publisher's site, or in a repository listed by OpenAlex on the day of checking. Authors are not contacted. The number left out for this reason is reported. This limits how far the results apply, and the paper says so.

**One study, one count.** Reports of the same participants and photographs count once, using the most detailed report. Studies that share a public dataset or biobank but ask different questions are counted separately. A sensitivity analysis keeps one study per dataset: the one that comes first in the random order.

## 6. Search

No search for Part B is run, not even to count records, before this protocol is posted.

- **Part A:** repeat the OpenAlex citation export and the PubMed search `AutoMorph AND (retinal OR fundus)`.
- **Part B:** PubMed and Europe PMC (which includes preprints). PubMed text:

`(retina*[tiab] OR fundus[tiab]) AND (vessel*[tiab] OR vascular[tiab] OR arteriol*[tiab] OR venul*[tiab]) AND (caliber*[tiab] OR calibre*[tiab] OR diameter*[tiab] OR width*[tiab] OR CRAE[tiab] OR CRVE[tiab]) AND (SIVA[tiab] OR "Singapore I Vessel Assessment"[tiab] OR IVAN[tiab] OR VAMPIRE[tiab] OR "MONA REVA"[tiab] OR VesselMap[tiab] OR ALTAIR[tiab] OR QUARTZ[tiab] OR RVPQMS[tiab] OR RMHAS[tiab] OR VascX[tiab] OR LUNet[tiab] OR PVBM[tiab] OR "deep learning"[tiab] OR "artificial intelligence"[tiab] OR "machine learning"[tiab] OR "neural network*"[tiab] OR automated[tiab] OR "semi-automated"[tiab] OR semiautomated[tiab] OR software[tiab]) AND 2022/01/01:3000/12/31[dp]`

The tool names are those in the 2026 review. Europe PMC uses the same terms in title and abstract fields with its own syntax. Date, exact text and number of records are logged for each search. Corrections to the syntax are logged with the reason. Studies whose title and abstract mention no software or automation will be missed; this is stated as a limitation.

## 7. Selection

Records from both sites are combined and duplicates removed. Records whose title or abstract shows that they used AutoMorph go to Part A. The remaining records are put in random order (seed 2027). The author screens titles and abstracts in that order. A record goes forward if it may be eligible, and when in doubt it goes forward. Its full text is then checked at once against Section 5. A study found at this step to have used AutoMorph goes to Part A and does not count toward the 60. Screening stops when 60 studies are eligible or the list ends. The number of records screened and not screened is reported. Reasons for exclusion at full text are recorded.

## 8. Data extraction

The submitted paper on image resolution (BPEX-107847, Supplementary note 1) said that this survey would need two people who read every paper. That plan changed because no second reader was available in the time set for the study. The steps below are what was done instead.

**First reading.** The author reads every included study and its supplement alone and fills in the form using the rules in Section 9. Every answer other than "not reported" has a supporting quotation and page. He practices first on five studies from Part A (list numbers 5, 36, 46, 151 and 213), and unclear wording in the form is fixed then. Those fixes are logged before Part B starts. The form for each study is locked when it is finished.

**Keyword script.** A script (not an AI tool) lists the pages on which set terms appear (pixel, resolution, camera, magnification, field, micrometer, calibration, conversion). It gives locations, not answers. For Part A, the author has already seen AI-drafted answers, which is a limitation.

**Second reading.** At least two days after the first reading of all Part B studies is finished, the author rereads 20 Part B studies drawn at random (seed 2027; all of them if fewer than 20 are included). He does this on a blank form, without seeing his first answers or any AI answers. Agreement between the two readings is calculated before any answer is changed (Section 10). Each disagreement is then settled by checking the paper, and the settled answer goes into the final form.

**AI check.** After the second reading, two AI tools, Claude (Anthropic) and ChatGPT (OpenAI), each answer the same items for every included study, with a quotation and page for each answer. They get the text from its free public address (for example PubMed Central), and no downloaded PDF is uploaded. If a tool cannot open a paper or its supplement, its answers for that study are recorded as "not checked by this tool", and the number of such studies is reported for each tool. The model name and the date are recorded for each tool. The author confirms that each AI quotation really appears in the paper before using it. He checks every disagreement with his answer against the paper and changes his answer only if the paper supports the change. The number of answers checked and the number changed are reported, by item. The AI tools are not counted as readers.

| Item | Recorded as |
|---|---|
| 1. Software | name; version or commit; fully or semi-automated |
| 2. Image size in pixels | reported for all, for some, not reported |
| 3. Camera | model for all, for some, not reported; number of models |
| 4. Field of view | reported for all, for some, not reported; number of settings |
| 5. Pixel size or calibration | value or method; default stated; not reported; and whether one scale was used for all images or one for each size, camera or image |
| 6. Unit of width | micrometers, pixels, relative or standardized, not reported |
| 7. Handling of scale across images | see Section 9 |
| 8. Eye magnification (refraction or axial length) | corrected; stated as not corrected; not mentioned |
| 9. Exclusions for image quality | rule reported; number reported |
| 10. Analysis code | available or not |
| 11. Width association in the abstract | yes or no |
| 12. Camera or image size given only in a cited source | yes (source) or no; the cited source is opened |
| 13. For the imbalance analysis | the comparison used; mean width and number of people in each group; unit |

## 9. Outcomes

**Main outcome (Part B):** the proportion of studies in which comparability of scale is *established from the report*, meaning the paper and its supplement. Each study is placed in one group, by applying the rules in this order:

1. **Established.** The paper states that all images had the same camera model and the same pixel dimensions; **or** it states a method that deals with differences: a pixel size for each camera, size or image, a scale-free unit, separate analysis for each camera or size, adjustment for camera or size, or resizing to a common resolution when all images share one stated field of view. This does not count as established if more than one field of view is reported and no method for handling it is stated; such a study goes to group 2.
2. **Differences reported, no handling stated.** More than one camera, size or field of view is stated, and no method from group 1.
3. **Partly reported.** One camera model for all images, but pixel dimensions not stated. One camera can save more than one size.
4. **Not reported.** None of the above can be decided from the paper.

Group 1 is compared with groups 2 to 4 together. All four are shown. "Established" means that a method was stated, not that it worked.

**Secondary outcomes:** each item in Section 8, for Part A and Part B separately.

**Imbalance analysis (secondary).**
- *Which studies qualify.* A study qualifies only if (a) one scale was applied to all images (a default pixel size, one conversion factor for the whole sample, or widths in pixels), (b) its images did not all have one stated size, and (c) it reports mean width in two groups. Studies that set the scale for each size, camera or image do not qualify. Widths in standardized units do not qualify. If the paper does not say how the scale was set, the study is counted as unclear and is not used. Studies that report only regression coefficients are counted and not used.
- *Which number.* If a study reports several comparisons, the first width comparison in the abstract is used, otherwise the first in the Results. If it reports several widths, arteriolar width or CRAE is used. Group 1 is the group with the larger mean and group 2 the group with the smaller mean. d = (mean in group 1 minus mean in group 2) / mean in group 2. The larger share of large images is assumed to be in group 1.
- *Calculation.* Assume that, with one fixed scale, measured width is in proportion to the number of pixels across the field. If images of the larger size give widths r times those of the smaller size, and shares p1 and p2 of groups 1 and 2 have the larger size, the imbalance needed is p1 - p2 = d(1 + p2(r - 1)) / (r - 1). p2 is set to 0.5. r is the ratio of the diameters of the field in pixels, not of the full image widths (for AutoMorph, the ratio of the crop diameters). r is the study's own if both sizes are reported; otherwise r = 1.25, 1.5 and 2 as "what if" values. These span a small to a large difference in size and were chosen by the author for illustration, not taken from data.
- *Summary.* For each value of r: the median, interquartile range and full range of the required imbalance, and the number of studies that would need more than 50 percentage points. With p2 = 0.5 that is impossible, so image size alone could not explain their difference at that r. A table of unnamed studies goes in the supplement. No cut-off is used to call an imbalance small.
- *Minimum number.* If fewer than 10 studies qualify, the calculation is reported as worked examples and not as a finding.
- *Limits.* Resolution can also change widths through segmentation, in either direction (Cunnac et al 2026 found wider vessels at lower resolution). The calculation leaves this out and uses only the change of scale. Error sizes measured in the author's earlier work are not used. The calculation shows what could happen, not what did happen, and no study is named.

## 10. Analysis

- Counts and percentages with Wilson 95% confidence intervals. No hypothesis tests. Part A and Part B are shown side by side and are not pooled or compared formally.
- **Agreement between the author's two readings:** percent agreement and Cohen's kappa with 95% confidence interval for items 2 to 9 and for the main outcome, in the 20 reread studies, before any answer is changed. Kappa is hard to read when one answer is very common, so percent agreement is the main agreement result.
- **AI check:** the number of answers that changed after the AI check, out of all answers checked, overall and by item.
- The main outcome and all other results are calculated from the final form, after both checks.
- **Sensitivity analyses of the main outcome:** group 3 counted as established; information in cited sources counted (item 12); peer-reviewed papers only; fully automated software only; one study per dataset; studies flagged as seen (Section 3) left out.
- Numbers are calculated by code from the locked form. The code, form and list of studies are made public. PDFs are not.
- Results are given in total. No named study is described as wrong.

## 11. Reporting

No finished reporting guideline for methodological studies was found on 2026-12-27; one (MISTIC) is in development. The paper will follow the PRISMA-ScR items on search, selection and charting, without claiming to be a scoping review. Use of AI is declared in the Methods.

"One human reader" is listed as a main limitation, with the steps taken to reduce it, for example: "All studies were read by one person, so some judgments could differ with another reader. To limit this, the rules were fixed in advance, 20 studies were read twice, and every answer was compared with two AI tools, which changed X of Y answers."

## 12. Changes

Changes after posting are added below with date, reason, and what had been seen at that time. The text above is not edited.

### Change 1, 2026-12-28: form clarifications before Part B
Reason: the practice reading of five Part A studies (Section 8) showed ambiguous wording. Seen at that time: the five practice studies; the Part B search results (titles only); no Part B record screened or read. The twelve clarifications are in `form_clarifications_v1.md`. They clarify the definitions in Sections 5, 8 and 9 without changing the questions, outcomes or analysis.

### Change 2, 2026-12-31: form clarifications 13 to 21 during Part B
Reason: wording questions that came up while Part B records were screened and read. Seen at that time: Part B orders 1 to 171 screened, with 60 eligible, so the stop rule in Section 7 was met at order 171; extraction under way for the eligible studies; no analysis in Section 10 run and no result computed. Each clarification is dated in `form_clarifications_v1.md` with the point in screening at which it was decided, and each is applied to every study, including those read before it. They clarify the definitions in Sections 5, 8 and 9 without changing the questions, outcomes or analysis.

### Change 3, 2027-01-01: shorter wait before the second reading
Section 8 says the second reading starts at least two days after the first reading of all Part B studies is finished. The first reading was finished on 2026-12-31 at 17:59 PST. The author decided to start the second reading on 2027-01-01, about one day later, to keep the project moving. The rest of the second reading is unchanged: 20 Part B studies drawn at random (seed 2027), read on a blank form without seeing the first answers or any AI answers, and agreement calculated before any answer is changed. Seen at that time: the first reading of all 60 Part B studies and of all 32 Part A studies; the 20 studies for the second reading not yet drawn; no AI answers obtained; no analysis in Section 10 run and no result computed. A shorter gap may let the author remember more of his first answers, which could raise agreement; this is reported as a limitation.
