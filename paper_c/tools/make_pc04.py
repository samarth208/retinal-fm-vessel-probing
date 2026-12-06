"""Builds notebooks/pc04_fullB_shard{0,1}_gpu.ipynb: experiment B full run under Amendment 4 (empirical pigmentation
direction E at 0.5x/1x/1.5x, matched gain-only / hue-only / noise-only controls, lens, optical melanin at realistic strength)
for all 300 experiment-B images, split into two shards of 150 images (one per GPU slot). Reuses PC01 cells 2 (recolor),
3 (AutoMorph setup), 4 (runner) and 9 (clean-up) verbatim; calibration is read from the frozen PC01 calibration.json."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc01 = json.load(open(ROOT/'notebooks'/'pc01_pilot_gpu.ipynb'))
s01 = [''.join(c['source']) for c in pc01['cells'] if c['cell_type'] == 'code']
CONDS = ['E05', 'E10', 'E15', 'EG', 'EH', 'NE', 'LY', 'MR']
for SHARD in (0, 1):
    cells = []
    md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
    code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
    md(f"""# PC04 shard {SHARD} - Paper C experiment B, full run (Amendment 4), GPU T4 x2
Images {SHARD*150}-{SHARD*150+149} of the 300 experiment-B images (b_sample.csv order from PC01). 8 recoloured conditions per image: {', '.join(CONDS)}.
Calibration frozen from PC01 (calibration.json). P0 (reference) segmentations and P0 masks for colour statistics come from PC01 stage 1.
Inputs: BRSET (brset-brazilian-multilabel-ophthalmological) and the output of notebook pc01-pilot-gpu. GPU T4 x2, internet ON.""")
    code(f'''# Cell 1 - setup
import os, sys, json, time, glob, shutil, subprocess, pathlib, threading, queue, traceback, io
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600; SHARD = {SHARD}
WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pc04_outputs'; OUT.mkdir(exist_ok=True)
IMAGES_DIR = glob.glob('/kaggle/input/**/fundus_photos', recursive=True)[0]
PC1 = pathlib.Path(sorted(glob.glob('/kaggle/input/**/pc01_outputs', recursive=True))[0]); print('images', IMAGES_DIR, '| pc01', PC1)
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
B = pd.read_csv(PC1/'b_sample.csv'); assert len(B) == 300
CAL0 = json.load(open(PC1/'calibration.json'))
IDS = list(B.image_id[SHARD*150:(SHARD+1)*150]); print('shard', SHARD, 'images', len(IDS), B.set_index('image_id').loc[IDS, 'camera'].value_counts().to_dict())
P0DIR = {{iid: PC1/f's1_chunk{{i//150:02d}}' for i, iid in enumerate(B.image_id)}}
print('P0 masks dir for shard:', sorted({{str(P0DIR[i].name) for i in IDS}}), flush=True)''')
    code(s01[1])   # recolor module
    code(s01[2])   # AutoMorph setup + M1 patch
    code(s01[3])   # runner (its make_bytes is replaced in cell 5)
    code(r'''# Cell 5 - Amendment 4 conditions (calibration frozen in PC01; nothing here uses any segmentation output)
CAL = {'a': CAL0['a'], 'b': CAL0['b']}
LOGTE = np.array(CAL0['E_logT']); TE = {k: np.exp(f*LOGTE) for k, f in [('E05', 0.5), ('E10', 1.0), ('E15', 1.5)]}
T_LY = np.array(CAL0['T']['LY'])
# MR: optical melanin direction, strength set so that its luminance factor on the P0 mean background colour equals E10's (median over the 300 P0 images)
cs = pd.read_csv(PC1/'colour_stats.csv'); cs = cs[(cs.cond == 'P0') & cs['lin_r'].notna()].drop_duplicates('image_id').set_index('image_id')
MU = cs.loc[[i for i in B.image_id if i in cs.index], ['lin_r','lin_g','lin_b']].values; Ymu = MU @ R.Y_W
TARGET = float(np.median((MU*TE['E10']) @ R.Y_W / Ymu))
f = lambda d: float(np.median((MU*R.t_melanin(d)) @ R.Y_W / Ymu)) - TARGET
lo_, hi_ = 0.0, 2.0
for _ in range(60):
    mid = (lo_+hi_)/2
    if f(mid) > 0: lo_ = mid
    else: hi_ = mid
D0_MR = (lo_+hi_)/2; T_MR = R.t_melanin(D0_MR)
print('E log T', LOGTE.round(4), '| T E05/E10/E15', {k: v.round(4).tolist() for k, v in TE.items()}, '| LY', T_LY.round(4).tolist())
print('MR d0', round(D0_MR, 5), 'T', T_MR.round(4).tolist(), '| target luminance factor', round(TARGET, 4), '| achieved', round(f(D0_MR)+TARGET, 4), flush=True)
GAIN = {}
def gain_E(iid):
    if iid not in GAIN:
        lin = orig_lin(iid); fv = fov_mask(lin); GAIN[iid] = float(R.luminance((lin*TE['E10'])[fv]).mean() / R.luminance(lin[fv]).mean())
    return GAIN[iid]
def make_bytes(iid, cond, seed):
    lin = orig_lin(iid); fv = fov_mask(lin)[..., None]
    nz = lambda t: R.noise_field(lin, t, CAL['a'], CAL['b'], seed)*fv
    if cond in TE: t = TE[cond]; u8 = R.render(lin, t, nz(t))
    elif cond == 'EG': t = np.full(3, gain_E(iid)); u8 = R.render(lin, t, nz(t))
    elif cond == 'EH': u8 = R.render(lin, TE['E10']/gain_E(iid))
    elif cond == 'NE': u8 = R.render(lin, np.ones(3), nz(TE['E10']))
    elif cond == 'LY': u8 = R.render(lin, T_LY, nz(T_LY))
    elif cond == 'MR': u8 = R.render(lin, T_MR, nz(T_MR))
    elif cond == 'P0': u8 = R.render(lin, np.ones(3))
    else: raise ValueError(cond)
    return R.jpeg_bytes(u8), float((u8 == 255).mean())
json.dump({'T': {**{k: v.tolist() for k, v in TE.items()}, 'LY': T_LY.tolist(), 'MR': T_MR.tolist()}, 'd0_MR': D0_MR, 'lum_target': TARGET, 'a': CAL['a'], 'b': CAL['b']}, open(OUT/'conditions.json', 'w'), indent=1)
print('conditions ready')''')
    code(r'''# Cell 6 - run: chunks of 12 images x 8 conditions = 96 inputs
CONDS = ''' + repr(CONDS) + r'''
SEED = {iid: 11 + i for i, iid in enumerate(B.image_id)}   # same seeds as PC01
TASKS = [([(iid, c, SEED[iid]) for iid in IDS[s:s+12] for c in CONDS], OUT/f'f{SHARD}_chunk{s//12:02d}') for s in range(0, len(IDS), 12)]
print('tasks', len(TASKS), 'inputs', sum(len(i) for i, _ in TASKS), flush=True)
run_tasks(TASKS, f'full{SHARD}', p0_dir_of=P0DIR)
print('run done | session h', round((time.time()-T_START)/3600, 2), flush=True)''')
    code(r'''# Cell 7 - manipulation checks (aggregates only)
try:
    comp = np.array(CAL0['pca_components'][0]); mean = np.array(CAL0['pca_mean']); rps = lambda ab: (np.asarray(ab) - mean) @ comp
    st = pd.DataFrame(STAT_ROWS); st = st[st['L'].notna()].copy(); st['rps'] = rps(st[['a','b']].values)
    base = cs.copy(); base['rps'] = rps(base[['a','b']].values)
    rows = []
    for c in CONDS:
        s = st[st.cond == c].drop_duplicates('image_id').set_index('image_id'); ids = s.index.intersection(base.index)
        dl = np.log(s.loc[ids, ['lin_r','lin_g','lin_b']].values) - np.log(base.loc[ids, ['lin_r','lin_g','lin_b']].values)
        rows.append({'cond': c, 'n': len(ids), 'median_dpig_sd': float(np.median(CAL0['pig_sign']*(s.loc[ids,'rps']-base.loc[ids,'rps'])/CAL0['rps_sd'])),
                     'median_dL': float(np.median(s.loc[ids,'L']-base.loc[ids,'L'])), 'median_dlogR': float(np.median(dl[:,0])), 'median_dlogG': float(np.median(dl[:,1])), 'median_dlogB': float(np.median(dl[:,2])),
                     'clip_frac_median': float(s.loc[ids,'clip_frac'].median()), 'clip_frac_max': float(s.loc[ids,'clip_frac'].max())})
    MC = pd.DataFrame(rows); print(MC.round(4).to_string()); MC.to_csv(OUT/'manipulation_checks.csv', index=False)
    print('observed high-minus-low RPS tertile: dL* about', round(CAL0['L_by_rps_tertile']['2'] - CAL0['L_by_rps_tertile']['0'], 2), '| dRPS (SD)', round(CAL0['E_rps_target']/CAL0['rps_sd'], 3))
    for c, k in [('E05', 0.5), ('E10', 1.0), ('E15', 1.5)]:
        r = MC.set_index('cond').loc[c]; got = np.array([r.median_dlogR, r.median_dlogG, r.median_dlogB]); tgt = k*LOGTE
        print(f'check (b) {c}: achieved', got.round(4), 'intended', tgt.round(4), '->', bool(np.all(np.abs(got-tgt) <= np.maximum(0.10*np.abs(tgt), 0.02))))
    sf = pd.DataFrame(status); n_in = int(sf.n_inputs.sum())
    print('segmentation outputs: skeletons', int(sf.n_skel.sum()), '| A/V process', int(sf.n_av_proc.sum()), 'of', n_in)
    print('GPU s per input per GPU', round(sf.sec.sum()/n_in, 2))
    gr = []
    for items, cdir in TASKS:
        fq = cdir/'M1/results_ensemble.csv'
        if fq.exists(): d = pd.read_csv(fq); d['cond'] = d['Name'].map(lambda n: stem(n).split('__')[1]); gr.append(d[['cond','Prediction']])
    G = pd.concat(gr, ignore_index=True); print('M1 grade counts by condition:\n', pd.crosstab(G.cond, G.Prediction).to_string())
except Exception: traceback.print_exc()''')
    code(s01[8])   # clean-up
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
    (ROOT/'notebooks'/f'pc04_fullB_shard{SHARD}_gpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written shard', SHARD, len(cells), 'cells')
