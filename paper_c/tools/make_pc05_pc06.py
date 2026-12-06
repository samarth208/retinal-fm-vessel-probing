"""Builds
- notebooks/pc05_fullB_features_shard{0..3}_cpu.ipynb: AutoMorph M3 for every PC04 chunk (f0_chunk00..12, f1_chunk00..12), chunks assigned to shards by
  their position in the sorted list modulo 4. M3 code = PB02d verbatim (same as PC02).
- notebooks/pc06_fullB_analysis_cpu.ipynb: pre-registered experiment-B analysis under Amendment 4 on all 300 images (P0 features from PC02, recoloured
  features from PC05), same analysis code as PC02 cell 4 with the Amendment-4 contrasts, plus the Amendment-4 reporting additions.
"""
import json, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc02 = json.load(open(ROOT/'notebooks'/'pc02_pilot_features_analysis_cpu.ipynb'))
s02 = [''.join(c['source']) for c in pc02['cells'] if c['cell_type'] == 'code']
NB = lambda cells: {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
def md(c, s): c.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(c, s): c.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

# ---------------- PC05 (M3 shards) ----------------
c1 = s02[0]
old_find = "PC1 = sorted(glob.glob('/kaggle/input/**/pc01_outputs', recursive=True)); print('pc01_outputs:', PC1); PC1 = PC1[0]\nCHUNKS = sorted(glob.glob(PC1+'/s1_chunk[0-9][0-9]')) + sorted(glob.glob(PC1+'/s2_chunk[0-9][0-9]'))\n"
assert c1.count(old_find) == 1
new_find = ("PC4 = sorted(glob.glob('/kaggle/input/**/pc04_outputs', recursive=True)); print('pc04_outputs:', PC4)\n"
            "ALLCH = sorted({os.path.basename(d): d for P in PC4 for d in glob.glob(P+'/f[01]_chunk[0-9][0-9]')}.items())\n"
            "CHUNKS = [d for i, (n, d) in enumerate(ALLCH) if i % NSHARD == SHARD]; print('all chunks', len(ALLCH), '| this shard', [os.path.basename(d) for d in CHUNKS])\n")
for SH in range(4):
    cells = []
    md(cells, f"# PC05 shard {SH} of 4 - AutoMorph M3 features for the PC04 full experiment-B copies (CPU)\nInputs: outputs of pc04-fullB-shard0-gpu and pc04-fullB-shard1-gpu. M3 code: PB02d verbatim (validated in Paper B; used unchanged in PC02).")
    code(cells, c1.replace("# Cell 1 - setup, locate PC01 outputs, AutoMorph M3 code (PB02d)", f"# Cell 1 - setup, locate PC04 outputs, AutoMorph M3 code (PB02d)\nSHARD, NSHARD = {SH}, 4")
                  .replace("OUT = '/kaggle/working/pc02_outputs'", "OUT = '/kaggle/working/pc05_outputs'").replace(old_find, new_find))
    code(cells, s02[1])
    code(cells, s02[2])
    (ROOT/'notebooks'/f'pc05_fullB_features_shard{SH}_cpu.ipynb').write_text(json.dumps(NB(cells), indent=1))

# ---------------- PC06 (analysis) ----------------
a = s02[3]
rep = [
 ("CONDS = ['M1','M2','M3','LY','G3','H3','N3','E']; KC = {'K1 melanin (M3)':'M3','K2 gain only (G3)':'G3','K3 hue only (H3)':'H3','K4 noise only (N3)':'N3','LY lens':'LY','E empirical':'E','M1':'M1','M2':'M2'}",
  "CONDS = ['E05','E10','E15','EG','EH','NE','LY','MR']; KC = {'K1 pigmentation (E10)':'E10','K2 gain only (EG)':'EG','K3 hue only (EH)':'EH','K4 noise only (NE)':'NE','LY lens':'LY','MR melanin model':'MR','E05':'E05','E15':'E15'}"),
 ("MARG = json.load(open(PC1+'/margins.json')); BS = pd.read_csv(PC1+'/b_sample.csv')", "MARG = json.load(open(PC1+'/margins.json')); BS = pd.read_csv(PC1+'/b_sample.csv')"),
 ("            lo, hi = np.nanpercentile(bm, [2.5, 97.5]); p = min(1.0, 2*min(np.mean(bm <= 0), np.mean(bm >= 0)))",
  "            lo, hi = np.nanpercentile(bm, [2.5, 97.5]); lo90, hi90 = np.nanpercentile(bm, [5, 95]); p = min(1.0, 2*min(np.mean(bm <= 0), np.mean(bm >= 0)))"),
 ("'mean_delta': float(np.nanmean(d)), 'ci_lo': lo, 'ci_hi': hi, 'p_boot': p,",
  "'mean_delta': float(np.nanmean(d)), 'ci_lo': lo, 'ci_hi': hi, 'ci90_lo': lo90, 'ci90_hi': hi90, 'n_missing_cond': int(v[c].isna().sum()), 'p_boot': p,"),
 ("    T['class_m_rep'] = [cls(r, r.m_rep) for r in T.itertuples()]; T['class_m_bio'] = [cls(r, r.m_bio) for r in T.itertuples()]",
  "    T['class_m_rep'] = [cls(r, r.m_rep) for r in T.itertuples()]; T['class_m_bio'] = [cls(r, r.m_bio) for r in T.itertuples()]\n    T['tost90_within_m_rep'] = (T.ci90_lo >= -T.m_rep) & (T.ci90_hi <= T.m_rep)"),
 ("    print(T[['contrast','target','n','mean_delta','ci_lo','ci_hi','p_boot','p_holm','delta_sd_between','m_rep','class_m_rep','m_bio','class_m_bio','share_abs_gt_mrep','icc_p0_c']].to_string(index=False, float_format=lambda x: f'{x:.4g}'))",
  "    print(T[['contrast','target','n','n_missing_cond','mean_delta','ci_lo','ci_hi','ci90_lo','ci90_hi','p_boot','p_holm','delta_sd_between','m_rep','class_m_rep','tost90_within_m_rep','m_bio','class_m_bio','share_abs_gt_mrep','icc_p0_c']].to_string(index=False, float_format=lambda x: f'{x:.4g}'))"),
 ("    hbin = all(g(cn, k) == 'robust' for cn in ['K2 gain only (G3)','K3 hue only (H3)'] for k in BIN)\n    hav = any(g('K2 gain only (G3)', k) == 'sensitive' for k in AV)\n    d1 = {k: boots[('K1 melanin (M3)', k)] for k in BIN+AV}",
  "    hbin = all(g(cn, k) == 'robust' for cn in ['K2 gain only (EG)','K3 hue only (EH)'] for k in BIN)\n    hav = any(g('K2 gain only (EG)', k) == 'sensitive' for k in AV)\n    d1 = {k: boots[('K1 pigmentation (E10)', k)] for k in BIN+AV}"),
 ("    print(f'H-mel (A/V minus binary mean |delta|/m_rep under K1): {hm:.3f} [{hlo:.3f}, {hhi:.3f}] -> supported: {bool(hlo > 0)}')",
  "    print(f'H-pig (A/V minus binary mean |delta|/m_rep under K1 = E10): {hm:.3f} [{hlo:.3f}, {hhi:.3f}] -> supported: {bool(hlo > 0)}')\n    def fam_sd(sel, idx=None): return np.mean([np.nanmean(np.abs(d1[k][0] if idx is None else d1[k][0][idx]))/MARG[k]['sd_between'] for k in sel])\n    hs = fam_sd(AV) - fam_sd(BIN); hsb = np.array([fam_sd(AV, r) - fam_sd(BIN, r) for r in RES]); print(f'  same comparison in between-person SD units (descriptive): {hs:.3f} [{np.percentile(hsb, 2.5):.3f}, {np.percentile(hsb, 97.5):.3f}]')"),
 ("        for dose, c in [(1,'M1'),(2,'M2'),(3,'M3')]:", "        for dose, c in [(1,'E05'),(2,'E10'),(3,'E15')]:"),
 ("    print('dose response over M1-M3 (delta per +1 SD chromatic melanin step):\\n', pd.DataFrame(dr).to_string(index=False, float_format=lambda x: f'{x:.4g}'))",
  "    print('dose response over E05, E10, E15 (delta per 0.5x E step):\\n', pd.DataFrame(dr).to_string(index=False, float_format=lambda x: f'{x:.4g}'))"),
 ("    pil_ids = sorted(set(F[F.cond == 'M3'].image_id) & set(F[F.cond == 'P0'].image_id)); print('pilot images with P0 and M3 features', len(pil_ids))",
  "    pil_ids = sorted(set(F[F.cond == 'E10'].image_id) & set(F[F.cond == 'P0'].image_id)); print('images with P0 and E10 features', len(pil_ids))"),
 ("    TB = analyse(Wb, pil_ids, 'PRIMARY (plausibility bounds applied)'); TB.to_csv(OUT+'/pilot_contrasts.csv', index=False)\n    TU = analyse(Wu, pil_ids, 'SENSITIVITY (no bounds)'); TU.to_csv(OUT+'/pilot_contrasts_unbounded.csv', index=False)",
  "    TB = analyse(Wb, pil_ids, 'PRIMARY (plausibility bounds applied)'); TB.to_csv(OUT+'/fullB_contrasts.csv', index=False)\n    TU = analyse(Wu, pil_ids, 'SENSITIVITY (no bounds)'); TU.to_csv(OUT+'/fullB_contrasts_unbounded.csv', index=False)"),
]
for o, n in rep:
    assert a.count(o) == 1, o[:80]
    a = a.replace(o, n)
# end-to-end QC analysis (Amendment 4 item 5): exclude copies graded reject (2) by AutoMorph, then rerun the primary analysis
a = a.replace("    Q = pd.read_csv(OUT+'/ALL_results_ensemble.csv');", "    Q = pd.read_csv(OUT+'/ALL_results_ensemble.csv');", 1)
qc = r'''
    rej = set(Q.loc[Q.Prediction.astype(int) == 2, 'image_id'] + '__' + Q.loc[Q.Prediction.astype(int) == 2, 'cond'])
    print('copies graded reject (2):', len(rej))
    if rej:
        Fq = F[~(F.image_id + '__' + F.cond).isin(rej)]; Wq = wide(Fq, True)
        TQ = analyse(Wq, pil_ids, 'SECONDARY end-to-end (reject-graded copies excluded)'); TQ.to_csv(OUT+'/fullB_contrasts_qc.csv', index=False)
'''
anchor = "    print('all 300 P0 grades:', Q[Q.cond == 'P0'].Prediction.value_counts().to_dict())\n"
assert a.count(anchor) == 1
a = a.replace(anchor, anchor + qc)
anchor2 = "    st = pd.read_csv(PC1+'/status.csv');"
assert a.count(anchor2) == 1
a = a.replace(anchor2, "    st = pd.read_csv(PC1+'/status.csv'); _ = None  # PC01 timing kept for reference\n   ")
a = a.replace("# Cell 4 - pre-registered experiment-B analysis on the 50 pilot images (aggregates only)", "# Cell 2 - pre-registered experiment-B analysis, Amendment 4 contrasts, all 300 images (aggregates only)")
setup = r'''# Cell 1 - setup: combine P0 features (PC02) and recoloured features (PC05 shards) into one table
import os, sys, glob, json, time, shutil, traceback
import numpy as np, pandas as pd
T0 = time.time(); OUT = '/kaggle/working/pc06_outputs'; os.makedirs(OUT, exist_ok=True)
PC1 = sorted(glob.glob('/kaggle/input/**/pc01_outputs', recursive=True))[0]
P2 = sorted(glob.glob('/kaggle/input/**/pc02_outputs', recursive=True))[0]
P5 = sorted(glob.glob('/kaggle/input/**/pc05_outputs', recursive=True)); print('pc01', PC1, '| pc02', P2, '| pc05 shards', len(P5))
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
for kind in ['Macular_Features', 'results_ensemble']:
    a2 = pd.read_csv(f'{P2}/ALL_{kind}.csv'); a2 = a2[a2.Name.map(lambda n: stem(n).split('__')[1] == 'P0')]
    parts = [a2] + [pd.read_csv(f'{p}/ALL_{kind}.csv') for p in P5 if os.path.exists(f'{p}/ALL_{kind}.csv')]
    df = pd.concat(parts, ignore_index=True); df.to_csv(f'{OUT}/ALL_{kind}.csv', index=False); print(kind, df.shape)
for p in P5:
    if os.path.exists(f'{p}/chunk_status.csv'): print(os.path.basename(os.path.dirname(p)), pd.read_csv(f'{p}/chunk_status.csv').drop(columns=['error'], errors='ignore').to_string(index=False))
'''
cells = []
md(cells, "# PC06 - Paper C experiment B, full analysis under Amendment 4 (CPU)\nInputs: pc01-pilot-gpu output (margins, b_sample), pc02 output (P0 features of the 300 images), pc05 shard outputs (features of the 2,400 recoloured copies). Analysis code = PC02 cell 4 with the Amendment-4 contrasts (K1 = E10, K2 = EG, K3 = EH, K4 = NE; secondary LY, MR; dose response E05/E10/E15), plus 90% CIs (TOST), per-condition missing counts, H-pig also in SD units (descriptive), and the end-to-end analysis excluding reject-graded copies. Aggregates only.")
code(cells, setup)
code(cells, a)
(ROOT/'notebooks'/'pc06_fullB_analysis_cpu.ipynb').write_text(json.dumps(NB(cells), indent=1))
print('written pc05 x4, pc06')
