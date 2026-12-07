"""Mock test of PC11b cells 2-5 with known answers.
Truth (912-grid units): A/V width delta = 0.01 dL* + 0.05 dproj_E; true age effect on A/V width = -0.10 per 10 y; binary targets insensitive.
AutoMorph units = 912 width x Scale_resolution (SR). SR of originals rises with age (21 + 0.08 x (age - 50)), and every recoloured copy has
SR_copy = SR_P0 x (1 + s_c) with s_c = -0.02 for E10/E15/EG/MR, 0 otherwise.
Expected: scale-corrected B deltas = truth x SR_P0 (E10 differs from 'as reported' by about -2% of width); G in 912 units: b_L about 0.01,
age coefficient about -0.10 (AutoMorph units: positive)."""
import json, os, pathlib, shutil, sys, time
import numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = json.load(open(ROOT/'notebooks'/'pc11b_scale_free_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc11b'); shutil.rmtree(M, ignore_errors=True); M.mkdir()
rng = np.random.default_rng(0); N = 600; NB_ = 120
ids = [f'img{i:05d}' for i in range(N)]; pids = [f'p{i//2}' for i in range(N)]
age = rng.uniform(20, 85, N); cam = np.where(rng.random(N) < 0.4, 'NIKON NF5050', 'Canon CR')
L = 45 + 0.25*(age-50) + rng.normal(0, 7, N); pE = -2.5 + rng.normal(0, 0.5, N)
uE = np.array([-0.7324, -0.3186, 0.6757]); u = (uE-uE.mean())/np.linalg.norm(uE-uE.mean())
lin_from = lambda pe, lv: np.exp(np.reshape(lv, (-1, 1)) + np.reshape(pe, (-1, 1))*u[None, :])
ana = pd.DataFrame({'image_id': ids, 'patient_id': pids, 'camera': cam})
labels = pd.DataFrame({'image_id': ids, 'patient_age': age.round(), 'patient_sex': rng.choice([1, 2], N), 'diabetes': rng.choice(['yes', 'no'], N),
                       'diabetic_retinopathy': rng.choice([0, 1], N, p=[.8, .2]), 'comorbidities': rng.choice(['hypertension', '0'], N)})
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
sens = {'vessel_density': (0, 0), 'fractal_dimension': (0, 0), 'mean_width': (0, 0), 'arteriolar_width': (0.01, 0.05), 'venular_width': (0.01, 0.05)}
ageb = {'vessel_density': 0, 'fractal_dimension': 0, 'mean_width': 0, 'arteriolar_width': -0.10, 'venular_width': -0.10}
base = {'vessel_density': 0.08, 'fractal_dimension': 1.4, 'mean_width': 5.0, 'arteriolar_width': 4.6, 'venular_width': 5.1}
WK = ['mean_width', 'arteriolar_width', 'venular_width']
SR = 21 + 0.08*(age - 50); medL, medP = np.median(L), np.median(pE)
w912 = {k: base[k] + ageb[k]*age/10 + sens[k][0]*(L-medL) + sens[k][1]*(pE-medP) + rng.normal(0, .02, N) for k in PRIM}
Yo = pd.DataFrame({k: (w912[k]*SR if k in WK else w912[k]) for k in PRIM}, index=pd.Index(ids, name='image_id'))
MARG = {k: {'m_rep': 0.05*(21 if k in WK else 1), 'sd_between': float(Yo[k].std()), 'bounds': (-1e9, 1e9)} for k in PRIM}
MARG['arteriolar_tortuosity'] = {'m_rep': 1.0, 'sd_between': 1.0, 'bounds': (-1e9, 1e9)}  # secondary key present in the real MARG (PC11b v1 failed on this)
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
def base_id(n): return stem(n).split('__')[0]
def variant(n):
    s = stem(n); return s.split('__')[1] if '__' in s else 'orig'
def crop_df(names, sr): sr = np.asarray(sr, float); return pd.DataFrame({'Name': names, 'centre_w': 1000, 'centre_h': 1000, 'radius': sr*912/16, 'Scale': 0, 'Scale_resolution': sr})
P1 = M/'pc01'/'pc01_outputs'; (P1/'s1_chunk00'/'M0').mkdir(parents=True); json.dump({'E_logT': list(uE)}, open(P1/'calibration.json', 'w'))
Bids = ids[:NB_]; lv0 = rng.normal(-1.5, 0.2, NB_); lin0 = lin_from(pE[:NB_], lv0)
pd.DataFrame({'image_id': Bids, 'cond': 'P0', 'L': L[:NB_], 'a': 0, 'b': 0, 'lin_r': lin0[:, 0], 'lin_g': lin0[:, 1], 'lin_b': lin0[:, 2]}).to_csv(P1/'colour_stats.csv', index=False)
crop_df([f'{i}__P0.png' for i in Bids], SR[:NB_]).to_csv(P1/'s1_chunk00'/'M0'/'crop_info.csv', index=False)
(M/'pb02'/'pb02_outputs'/'chunk00'/'M0').mkdir(parents=True); crop_df([f'{i}.png' for i in ids], SR).to_csv(M/'pb02'/'pb02_outputs'/'chunk00'/'M0'/'crop_info.csv', index=False)
CONDS = {'E05': (-5.5, 0.3), 'E10': (-10.5, 0.6), 'E15': (-14.8, 0.9), 'EG': (-10.2, 0.0), 'EH': (-0.3, 0.6), 'LY': (-3.6, -0.2), 'MR': (-10, -0.4), 'NE': (0, 0)}
SC = {c: (-0.02 if c in ('E10', 'E15', 'EG', 'MR') else 0.0) for c in CONDS}
rows, feats, crops = [], [], {0: [], 1: []}
for j, iid in enumerate(Bids):
    feats.append({'Name': f'{iid}__P0.png', **{c: Yo.loc[iid, k] for k, c in PRIM.items()}})
    for cnd, (dl, dp) in CONDS.items():
        dlj, dpj = dl + rng.normal(0, 0.5), dp + rng.normal(0, 0.05); lin = lin_from(np.array([pE[j] + dpj]), lv0[j] - 0.1)[0]
        rows.append({'image_id': iid, 'cond': cnd, 'L': L[j] + dlj, 'a': 0, 'b': 0, 'lin_r': lin[0], 'lin_g': lin[1], 'lin_b': lin[2]})
        src = SR[j]*(1 + SC[cnd]); crops[j % 2].append((f'{iid}__{cnd}.png', src))
        feats.append({'Name': f'{iid}__{cnd}.png', **{c: ((w912[k][j] + sens[k][0]*dlj + sens[k][1]*dpj + rng.normal(0, .005))*src if k in WK else Yo.loc[iid, k] + rng.normal(0, 1e-4)) for k, c in PRIM.items()}})
cs = pd.DataFrame(rows)
for s in (0, 1):
    d = M/f'pc04s{s}'/'pc04_outputs'; (d/f'f{s}_chunk00'/'M0').mkdir(parents=True); cs[cs.image_id.isin(Bids[s::2])].to_csv(d/'colour_stats.csv', index=False)
    crop_df([n for n, _ in crops[s]], [v for _, v in crops[s]]).to_csv(d/f'f{s}_chunk00'/'M0'/'crop_info.csv', index=False)
(M/'pc06'/'pc06_outputs').mkdir(parents=True); pd.DataFrame(feats).to_csv(M/'pc06'/'pc06_outputs'/'ALL_Macular_Features.csv', index=False)
(M/'pc07'/'pc07_outputs').mkdir(parents=True); pd.DataFrame({'image_id': ids, 'L': L, 'proj_E': pE, 'rps': -0.5*(L-medL) + rng.normal(0, 5, N)}).to_csv(M/'pc07'/'pc07_outputs'/'g_colour.csv', index=False)
IMG = M/'img'; IMG.mkdir()
for iid in ids[:30]: Image.fromarray(np.zeros((8, 6, 3), np.uint8)).save(IMG/f'{iid}.jpg')
OUT = M/'out'; OUT.mkdir(); T_START = time.time()
g = dict(__name__='__main__', ana=ana, labels=labels, Yo=Yo, MARG=MARG, PRIM=PRIM, stem=stem, base_id=base_id, variant=variant, OUT=OUT, T_START=T_START, IMAGES_DIR=str(IMG),
         os=os, sys=sys, json=json, time=time, glob=__import__('glob'), pathlib=pathlib, np=np, pd=pd, Image=Image)
for c in cells[1:]:
    exec(c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('B_N = 2000', 'B_N = 150').replace('range(2000)', 'range(150)').replace('W_REPS[:1000]', 'W_REPS[:100]'), g)
RB_ = g['RB_']; S = g['S']
print('\nCHECKS')
e = RB_[(RB_.cond == 'E10') & RB_.target.isin(['arteriolar_width'])][['version', 'mean_delta']]
tru = np.mean([(0.01*(r.L - L[ids.index(r.image_id)]) + 0.05*0) for r in []] or [np.nan])
print('E10 arteriolar delta as reported vs scale-corrected (corrected should be about 0.01*(-10.5)*21 + 0.05*0.6*21 = -1.57; reported about 2% of 4.6*21 lower = -3.5):', e.round(3).values.tolist())
print('NE (no scale change): as reported = corrected:', RB_[(RB_.cond == 'NE') & (RB_.target == 'venular_width')][['version', 'mean_delta']].round(4).values.tolist())
a = S[(S.covariate == 'age10') & (S.scenario == 'no correction')][['target', 'beta', 'lo', 'hi']]; print('G age coefficient in 912 units (truth A/V -0.10, mean width 0):\n', a.round(4).to_string(index=False))
