"""Builds notebooks/pc02_pilot_features_analysis_cpu.ipynb: AutoMorph M3 features for every PC01 input (CPU), then the
pre-registered experiment-B analysis on the 50 pilot images. M3 code is PB02d's (validated pixel-identical, all 72 features)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pb = json.load(open(ROOT.parent/'Paper_B'/'notebooks'/'pb02d_main_shard0.ipynb'))
pbsrc = [''.join(c['source']) for c in pb['cells'] if c['cell_type'] == 'code']
c1 = pbsrc[0]; AMSETUP = c1[c1.index("AM = '/kaggle/working/AutoMorph'"):]   # AutoMorph sparse clone + KEYS/SCRIPTS/OUTFILES, verbatim
FUNCS = pbsrc[1]                                                                 # regen_process / run_odc / run_m3 / process_chunk, verbatim
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC02 - Paper C pilot: AutoMorph M3 features for all PC01 inputs, then the pre-registered experiment-B analysis (CPU)
Input: output of notebook pc01-pilot-gpu (`pc01_outputs`: s1_chunk00..01 = P0 x 300, s2_chunk00..04 = 8 conditions x 50 pilot images, margins.json, calibration.json, b_sample.csv, colour_stats.csv).
M3: PB02d code verbatim (rebuild `*_process` masks from saved `resize_binary` / `artery_vein/resized`, AutoMorph `optic_disc_centre()`, unmodified M3 scripts); validated in Paper B (pixel-identical masks, all 72 features).
Analysis (pre-registration Sections 6 and 10, Amendments 1-2): per image delta = y(c) - y(P0) on the 50 pilot images; patient-clustered bootstrap (2,000, seed 11, same resamples for every contrast); robust / sensitive / inconclusive vs m_rep with Holm across the 5 primary targets per contrast; also vs m_bio; ICC(P0, c); share |delta| > m_rep; dose response over M1-M3; H-bin, H-AV, H-mel; M1 grade changes. Pilot (n = 50): reported as pilot results.
Implementation choices fixed before any output is seen: feature values outside the plausibility bounds used for the margins (median +- 5 robust SD over the 2,425 originals) are set to missing for every condition, and an unbounded sensitivity analysis is printed; bootstrap two-sided p = 2 x min(share of resampled means <= 0, share >= 0), Holm on these; ICC = ICC(2,1) absolute agreement.
BRSET per-image data stay on Kaggle (DUA); only aggregates are printed.""")
code(r'''# Cell 1 - setup, locate PC01 outputs, AutoMorph M3 code (PB02d)
import os, sys, glob, json, time, shutil, subprocess, traceback, ast
import numpy as np, pandas as pd, cv2
from skimage import io, measure
from skimage.morphology import remove_small_objects
T0 = time.time(); BUDGET_S = 9.5*3600
OUT = '/kaggle/working/pc02_outputs'; os.makedirs(OUT+'/per_chunk', exist_ok=True)
def n_files(p): return len(os.listdir(p)) if os.path.isdir(p) else 0
LEAD = 'M2/binary_vessel/macular_centred_binary_skeleton'
PC1 = sorted(glob.glob('/kaggle/input/**/pc01_outputs', recursive=True)); print('pc01_outputs:', PC1); PC1 = PC1[0]
CHUNKS = sorted(glob.glob(PC1+'/s1_chunk[0-9][0-9]')) + sorted(glob.glob(PC1+'/s2_chunk[0-9][0-9]'))
for d in CHUNKS: print('  ', os.path.basename(d), '| skeletons', n_files(f'{d}/{LEAD}'), '| resize_binary', n_files(f'{d}/M2/binary_vessel/resize_binary'), '| av resized', n_files(f'{d}/M2/artery_vein/resized'))
''' + AMSETUP)
code(FUNCS)
code(r'''# Cell 3 - M3 over every PC01 chunk
status = []
for ci, cdir in enumerate(CHUNKS):
    name = os.path.basename(cdir); durs = [r['sec'] for r in status]; est = 1.3*np.mean(durs) if durs else 0
    if time.time()-T0 + est > BUDGET_S: print('budget: stopping before', name); break
    t0 = time.time(); row = {'chunk': name}
    try:
        info, m = process_chunk(cdir, f'/kaggle/working/m3/{name}', None); row.update(info)
        if m is not None:
            m.to_csv(f'{OUT}/per_chunk/{name}_Macular_Features.csv', index=False); row['rows'] = len(m)
            row['vd_nonmissing'] = int(m['Vessel_density'].notna().sum()) if 'Vessel_density' in m else 0
        q = glob.glob(f'{cdir}/M1/*.csv')
        if q: pd.read_csv(q[0]).to_csv(f'{OUT}/per_chunk/{name}_results_ensemble.csv', index=False)
        shutil.rmtree(f'/kaggle/working/m3/{name}', ignore_errors=True)
    except Exception: row['error'] = traceback.format_exc()[-400:]
    row['sec'] = round(time.time()-t0, 1); status.append(row); pd.DataFrame(status).to_csv(OUT+'/chunk_status.csv', index=False)
    print({k: v for k, v in row.items() if k != 'error'}, f'| total {(time.time()-T0)/60:.1f} min', flush=True)
    if 'error' in row: print('ERROR:', row['error'], flush=True)
    if ci == 0 and row.get('vd_nonmissing', 0) == 0: print('EARLY STOP: first chunk gave no vessel density'); break
for kind in ['Macular_Features', 'results_ensemble']:
    parts = [pd.read_csv(p) for p in sorted(glob.glob(f'{OUT}/per_chunk/*_{kind}.csv'))]; parts = [p for p in parts if len(p)]
    if parts: pd.concat(parts, ignore_index=True).to_csv(f'{OUT}/ALL_{kind}.csv', index=False)
shutil.rmtree(AM, ignore_errors=True); print('M3 done, minutes', round((time.time()-T0)/60, 1), flush=True)''')
code(r'''# Cell 4 - pre-registered experiment-B analysis on the 50 pilot images (aggregates only)
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
SEC = {'arteriolar_tortuosity':'Artery_Distance_tortuosity','venular_tortuosity':'Vein_Distance_tortuosity','arteriolar_fd':'Artery_Fractal_dimension','venular_fd':'Vein_Fractal_dimension','crae':'CRAE_Knudtson_zone_b','crve':'CRVE_Knudtson_zone_b'}
ALLT = {**PRIM, **SEC}; BIN = ['vessel_density','fractal_dimension','mean_width']; AV = ['arteriolar_width','venular_width']
CONDS = ['M1','M2','M3','LY','G3','H3','N3','E']; KC = {'K1 melanin (M3)':'M3','K2 gain only (G3)':'G3','K3 hue only (H3)':'H3','K4 noise only (N3)':'N3','LY lens':'LY','E empirical':'E','M1':'M1','M2':'M2'}
MARG = json.load(open(PC1+'/margins.json')); BS = pd.read_csv(PC1+'/b_sample.csv')
def load_features(path):
    f = pd.read_csv(path); f['image_id'] = f.Name.map(lambda n: stem(n).split('__')[0]); f['cond'] = f.Name.map(lambda n: stem(n).split('__')[1])
    return f.drop_duplicates(['image_id','cond'])
def wide(f, bounded=True):
    W = {}
    for k, c in ALLT.items():
        v = f.pivot(index='image_id', columns='cond', values=c).apply(pd.to_numeric, errors='coerce').replace(-1, np.nan)
        if bounded: lo, hi = MARG[k]['bounds']; v = v.where((v >= lo) & (v <= hi))
        W[k] = v
    return W
def icc21(x, y):
    X = np.c_[x, y]; X = X[~np.isnan(X).any(1)]; n, k = X.shape
    if n < 3: return np.nan
    gm = X.mean(); msr = k*((X.mean(1)-gm)**2).sum()/(n-1); msc = n*((X.mean(0)-gm)**2).sum()/(k-1)
    mse = ((X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + gm)**2).sum()/((n-1)*(k-1))
    return float((msr-mse)/(msr + (k-1)*mse + k*(msc-mse)/n))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (m-r)*p[i])); adj[i] = run
    return adj
def analyse(W, ids, label, B_N=2000):
    pid = BS.set_index('image_id').loc[ids, 'patient_id'].values; up = np.unique(pid); rng = np.random.default_rng(11)
    groups = {p: np.where(pid == p)[0] for p in up}; RES = [np.concatenate([groups[p] for p in rng.choice(up, len(up))]) for _ in range(B_N)]   # same resamples for every contrast
    rows, boots = [], {}
    for cn, c in KC.items():
        for k in ALLT:
            v = W[k].reindex(ids)
            if c not in v or 'P0' not in v: continue
            d = (v[c] - v['P0']).values; ok = ~np.isnan(d)
            bm = np.array([np.nanmean(d[r]) for r in RES]); boots[(cn, k)] = (d, bm)
            lo, hi = np.nanpercentile(bm, [2.5, 97.5]); p = min(1.0, 2*min(np.mean(bm <= 0), np.mean(bm >= 0)))
            mr, mb, sd = MARG[k]['m_rep'], MARG[k]['m_bio'], MARG[k]['sd_between']
            rows.append({'contrast': cn, 'target': k, 'primary': k in PRIM, 'n': int(ok.sum()), 'mean_delta': float(np.nanmean(d)), 'ci_lo': lo, 'ci_hi': hi, 'p_boot': p,
                         'delta_sd_between': float(np.nanmean(d))/sd, 'm_rep': mr, 'm_bio': mb, 'share_abs_gt_mrep': float(np.mean(np.abs(d[ok]) > mr)) if ok.any() else np.nan,
                         'icc_p0_c': icc21(v['P0'].values, v[c].values)})
    T = pd.DataFrame(rows); T['p_holm'] = np.nan
    for cn in T.contrast.unique():
        m = (T.contrast == cn) & T.primary; T.loc[m, 'p_holm'] = holm(T.loc[m, 'p_boot'].values)
    def cls(r, marg):
        if r.ci_lo >= -marg and r.ci_hi <= marg: return 'robust'
        if r.primary and r.p_holm < 0.05 and abs(r.mean_delta) > marg: return 'sensitive'
        if (not r.primary) and r.p_boot < 0.05 and abs(r.mean_delta) > marg: return 'sensitive (unadjusted)'
        return 'inconclusive'
    T['class_m_rep'] = [cls(r, r.m_rep) for r in T.itertuples()]; T['class_m_bio'] = [cls(r, r.m_bio) for r in T.itertuples()]
    pd.set_option('display.width', 250)
    print(f'\n===== {label}: {len(ids)} pilot images, {len(up)} patients =====')
    print(T[['contrast','target','n','mean_delta','ci_lo','ci_hi','p_boot','p_holm','delta_sd_between','m_rep','class_m_rep','m_bio','class_m_bio','share_abs_gt_mrep','icc_p0_c']].to_string(index=False, float_format=lambda x: f'{x:.4g}'))
    g = lambda cn, k: T.set_index(['contrast','target']).loc[(cn, k), 'class_m_rep']
    hbin = all(g(cn, k) == 'robust' for cn in ['K2 gain only (G3)','K3 hue only (H3)'] for k in BIN)
    hav = any(g('K2 gain only (G3)', k) == 'sensitive' for k in AV)
    d1 = {k: boots[('K1 melanin (M3)', k)] for k in BIN+AV}
    def fam(sel, idx=None): return np.mean([np.nanmean(np.abs(d1[k][0] if idx is None else d1[k][0][idx]))/MARG[k]['m_rep'] for k in sel])
    hm = fam(AV) - fam(BIN); hmb = np.array([fam(AV, r) - fam(BIN, r) for r in RES]); hlo, hhi = np.percentile(hmb, [2.5, 97.5])
    print(f'H-bin (all 3 binary targets robust under K2 and K3): {hbin}')
    print(f'H-AV (>=1 A/V target sensitive under K2): {hav}')
    print(f'H-mel (A/V minus binary mean |delta|/m_rep under K1): {hm:.3f} [{hlo:.3f}, {hhi:.3f}] -> supported: {bool(hlo > 0)}')
    dr = []
    for k in PRIM:
        v = W[k].reindex(ids); x, y = [], []
        for dose, c in [(1,'M1'),(2,'M2'),(3,'M3')]:
            if c in v: dd = (v[c]-v['P0']).values; ok = ~np.isnan(dd); x += [dose]*int(ok.sum()); y += list(dd[ok])
        if len(set(x)) >= 2: sl = np.polyfit(x, y, 1)[0]; dr.append({'target': k, 'slope_per_SD_step': sl, 'slope_over_m_rep': sl/MARG[k]['m_rep']})
    print('dose response over M1-M3 (delta per +1 SD chromatic melanin step):\n', pd.DataFrame(dr).to_string(index=False, float_format=lambda x: f'{x:.4g}'))
    return T
try:
    F = load_features(OUT+'/ALL_Macular_Features.csv'); print('feature rows', len(F), '| by condition', F.cond.value_counts().to_dict())
    pil_ids = sorted(set(F[F.cond == 'M3'].image_id) & set(F[F.cond == 'P0'].image_id)); print('pilot images with P0 and M3 features', len(pil_ids))
    Wb = wide(F, True); Wu = wide(F, False)
    for k in PRIM: print(f'  bounds set to missing, {k}:', int(Wu[k].notna().sum().sum() - Wb[k].notna().sum().sum()))
    TB = analyse(Wb, pil_ids, 'PRIMARY (plausibility bounds applied)'); TB.to_csv(OUT+'/pilot_contrasts.csv', index=False)
    TU = analyse(Wu, pil_ids, 'SENSITIVITY (no bounds)'); TU.to_csv(OUT+'/pilot_contrasts_unbounded.csv', index=False)
    Q = pd.read_csv(OUT+'/ALL_results_ensemble.csv'); Q['image_id'] = Q.Name.map(lambda n: stem(n).split('__')[0]); Q['cond'] = Q.Name.map(lambda n: stem(n).split('__')[1])
    Q = Q.drop_duplicates(['image_id','cond']); Qw = Q.pivot(index='image_id', columns='cond', values='Prediction').reindex(pil_ids)
    print('\nM1 grade (0 good, 1 usable, 2 reject) by condition, pilot images:\n', pd.concat({c: Qw[c].value_counts() for c in ['P0']+CONDS if c in Qw}, axis=1).fillna(0).astype(int).to_string())
    print('grade changed vs P0 (share of pilot images):', {c: round(float((Qw[c] != Qw['P0']).mean()), 3) for c in CONDS if c in Qw})
    print('all 300 P0 grades:', Q[Q.cond == 'P0'].Prediction.value_counts().to_dict())
    st = pd.read_csv(PC1+'/status.csv'); print('\nPC01 GPU s per input per GPU:', round(st.sec.sum()/st.n_inputs.sum(), 2), '| by stage', st.groupby('stage').apply(lambda d: round(d.sec.sum()/d.n_inputs.sum(), 2)).to_dict())
except Exception: traceback.print_exc()
print('TOTAL minutes', round((time.time()-T0)/60, 1))''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc02_pilot_features_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
