"""Mock test of PC13 cell 2 (= PC09 + exclusion of 951x874 images). The first 40 originals after the B images are made 951x874, young (age 20-28) and with widths x0.3 (as AutoMorph default units do); the B sample has none. Expected: results as the PC09 mock (age 1.0 at full transfer), 40 excluded.
Original PC09 mock description:  (post hoc transfer analysis), same synthetic world as mock_test_pc08 on synthetic data with a known answer.
Truth: arteriolar and venular width delta = 0.3 x dL* + 2.0 x dproj_E (+ noise); binary targets insensitive.
Originals: width = 1.0 x age10 (biology) + 0.3 x (L* - median) + 2.0 x (proj_E - median) (measurement bias); L* correlated with age.
Expected: sensitivities recovered; corrected age coefficient for A/V widths close to 1.0, raw one inflated; binary targets unchanged."""
import json, os, pathlib, shutil, sys, time, glob
import numpy as np, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = json.load(open(ROOT/'notebooks'/'pc13_g_transfer_no_lowres_cpu.ipynb')); cell2 = ''.join(nb['cells'][2]['source'])
M = pathlib.Path('/tmp/mock_pc13'); shutil.rmtree(M, ignore_errors=True)
rng = np.random.default_rng(0); N = 600; NB_ = 120
ids = [f'img{i:05d}' for i in range(N)]; pids = [f'p{i//2}' for i in range(N)]
age = rng.uniform(20, 85, N); cam = np.where(rng.random(N) < 0.4, 'NIKON NF5050', 'Canon CR')
L = 45 + 0.25*(age-50) + 8*(cam == 'NIKON NF5050') + rng.normal(0, 7, N); pE = -2.5 + 0.004*(age-50) + rng.normal(0, 0.5, N)
uE = np.array([-0.7324, -0.3186, 0.6757]); u = (uE-uE.mean())/np.linalg.norm(uE-uE.mean())
def lin_from(pe, lv):  # build lin rgb with given chromatic projection pe (mean log = lv)
    return np.exp(np.reshape(lv, (-1, 1)) + np.reshape(pe, (-1, 1))*u[None, :])
ana = pd.DataFrame({'image_id': ids, 'patient_id': pids, 'camera': cam})
labels = pd.DataFrame({'image_id': ids, 'patient_age': np.where(rng.random(N) < 0.3, np.nan, age.round()), 'patient_sex': rng.choice([1, 2], N),
                       'diabetes': rng.choice(['yes', 'no'], N), 'diabetic_retinopathy': rng.choice([0, 1], N, p=[.8, .2]),
                       'comorbidities': rng.choice(['diabetes1, hypertension', 'SAH', '', 'hypertension'], N)})
labels.loc[labels.comorbidities == '', 'comorbidities'] = np.nan
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
sens = {'vessel_density': (0, 0), 'fractal_dimension': (0, 0), 'mean_width': (0, 0), 'arteriolar_width': (0.3, 2.0), 'venular_width': (0.3, 2.0)}
base = {'vessel_density': 0.08, 'fractal_dimension': 1.4, 'mean_width': 60, 'arteriolar_width': 70, 'venular_width': 80}
medL, medP = np.median(L), np.median(pE)
Yo = pd.DataFrame({k: base[k] + 1.0*age/10 + sens[k][0]*(L-medL) + sens[k][1]*(pE-medP) + rng.normal(0, 1, N) for k in PRIM}, index=pd.Index(ids, name='image_id'))
SM = ids[NB_:NB_+40]; age[NB_:NB_+40] = rng.uniform(20, 28, 40); labels.loc[NB_:NB_+39, 'patient_age'] = age[NB_:NB_+40].round()
for k in ['mean_width','arteriolar_width','venular_width']: Yo.loc[SM, k] = Yo.loc[SM, k]*0.3
from PIL import Image
IMG = M/'img'; IMG.mkdir(parents=True)
for iid in SM: Image.fromarray(np.zeros((874, 951, 3), np.uint8)).save(IMG/f'{iid}.jpg')
MARG = {k: {'m_rep': 1.0, 'sd_between': float(Yo[k].std()), 'm_bio': 0.2*float(Yo[k].std()), 'bounds': (-1e9, 1e9)} for k in PRIM}
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
# pc01: calibration + P0 colour of B images (first NB_ originals)
(M/'pc01'/'pc01_outputs').mkdir(parents=True); json.dump({'E_logT': list(uE)}, open(M/'pc01'/'pc01_outputs'/'calibration.json', 'w'))
Bids = ids[:NB_]; lv0 = rng.normal(-1.5, 0.2, NB_); lin0 = lin_from(pE[:NB_], lv0)
pd.DataFrame({'image_id': Bids, 'cond': 'P0', 'L': L[:NB_], 'a': 0, 'b': 0, 'lin_r': lin0[:, 0], 'lin_g': lin0[:, 1], 'lin_b': lin0[:, 2]}).to_csv(M/'pc01'/'pc01_outputs'/'colour_stats.csv', index=False)
CONDS = {'E05': (-5.5, 0.3), 'E10': (-10.5, 0.6), 'E15': (-14.8, 0.9), 'EG': (-10.2, 0.0), 'EH': (-0.3, 0.6), 'LY': (-3.6, -0.2), 'MR': (-10, -0.4), 'NE': (0, 0)}
rows, feats = [], []
for j, i in enumerate(Bids):
    for k in PRIM: feats.append(None)
for j, iid in enumerate(Bids):
    fr = {'Name': f'{iid}__P0.png', **{c: Yo.loc[iid, k] for k, c in PRIM.items()}}; feats_row = [fr]
    for cnd, (dl, dp) in CONDS.items():
        dlj, dpj = dl + rng.normal(0, 0.5), dp + rng.normal(0, 0.05); lin = lin_from(np.array([pE[j] + dpj]), lv0[j] - 0.1)[0]
        rows.append({'image_id': iid, 'cond': cnd, 'L': L[j] + dlj, 'a': 0, 'b': 0, 'lin_r': lin[0], 'lin_g': lin[1], 'lin_b': lin[2]})
        feats_row.append({'Name': f'{iid}__{cnd}.png', **{c: Yo.loc[iid, k] + 0.05 + sens[k][0]*dlj + sens[k][1]*dpj + rng.normal(0, 0.3) for k, c in PRIM.items()}})
    feats += feats_row
feats = [x for x in feats if x is not None]
cs = pd.DataFrame(rows)
for s in (0, 1):
    d = M/f'pc04s{s}'/'pc04_outputs'; d.mkdir(parents=True); cs[cs.image_id.isin(Bids[s::2])].to_csv(d/'colour_stats.csv', index=False)
(M/'pc06'/'pc06_outputs').mkdir(parents=True); pd.DataFrame(feats).to_csv(M/'pc06'/'pc06_outputs'/'ALL_Macular_Features.csv', index=False)
(M/'pc07'/'pc07_outputs').mkdir(parents=True)
pd.DataFrame({'image_id': ids, 'L': L, 'proj_E': pE, 'rps': -0.5*(L-medL) + rng.normal(0, 5, N)}).to_csv(M/'pc07'/'pc07_outputs'/'g_colour.csv', index=False)
OUT = pathlib.Path('/tmp/mock_pc13_out'); OUT.mkdir(exist_ok=True); T_START = time.time()
g = globals(); g.update(dict(IMAGES_DIR=str(IMG), Image=Image, ana=ana, labels=labels, Yo=Yo, MARG=MARG, PRIM=PRIM, stem=stem, OUT=OUT, T_START=T_START))
exec(cell2.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('B_N = 2000', 'B_N = 200').replace('W_REPS[:1000]', 'W_REPS[:100]'), g)
S = g['S']; L_ = g['L_']; GRD = g['GRD']
print('\nCHECKS')
print('empirical lambda (truth: full transfer, expect about 1 for A/V):\n', L_.round(3).to_string(index=False))
a = S[(S.covariate == 'age10') & S.target.isin(['arteriolar_width','venular_width'])].pivot_table(index='target', columns='scenario', values='beta', aggfunc='first')
print('age beta by scenario (truth 1.0 under full transfer):\n', a.round(3).to_string())
f = S[S.scenario == 'full transfer (pre-registered)'].set_index(['target','covariate']).beta; gg = GRD[np.isclose(GRD['lambda'], 1.0)].set_index(['target','covariate']).beta
print('grid lambda=1 equals full-transfer row:', bool(np.allclose(f.sort_index().values, gg.sort_index().values)))
g0 = GRD[(GRD.target == 'arteriolar_width') & (GRD.covariate == 'age10')].sort_values('lambda').beta.values; print('linear in lambda (2nd differences ~0):', float(np.abs(np.diff(g0, 2)).max()))
