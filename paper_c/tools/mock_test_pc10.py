"""Mock test of PC10 with the REAL AutoMorph M3 code (commit 9a953e5, sparse clone at /tmp/am) on synthetic vessel trees.
Truth: manual mask = full synthetic tree; AutoMorph map = same tree with the thinnest branches removed and vessels eroded, more so in
darker images (lower L*). Expected: AutoMorph VD and FD below manual (negative bias); error more negative at lower L* (positive slope
on L*); M3 runs for both maps with identical disc input; fundus_prep alignment is replaced by identity (stub)."""
import os, sys, json, shutil, types, time, pathlib
import numpy as np, pandas as pd, cv2
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = json.load(open(ROOT/'notebooks'/'pc10_c_fives_m3_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc10'); shutil.rmtree(M, ignore_errors=True)
INP = M/'input'; WORK = M/'work'; (WORK).mkdir(parents=True)
shutil.copytree('/tmp/am', WORK/'AutoMorph', ignore=shutil.ignore_patterns('Saved_model', 'ALL-AV', '.git'))
rng = np.random.default_rng(0); N = 24; S = 1200
def tree(seed, thin_drop):
    r = np.random.default_rng(seed); img = np.zeros((S, S), np.uint8); cx, cy = 820, 600
    for k in range(10):
        ang = r.uniform(0, 2*np.pi); x, y = cx, cy; w = int(r.integers(5, 10))
        for step in range(60):
            ang += r.normal(0, 0.15); nx, ny = int(x + 14*np.cos(ang)), int(y + 14*np.sin(ang))
            cv2.line(img, (x, y), (nx, ny), 255, max(1, w)); x, y = nx, ny
            if step % 12 == 11:
                w = max(1, w-1); a2 = ang + r.choice([-1, 1])*0.7; bx, by = x, y
                for s2 in range(25):
                    a2 += r.normal(0, 0.2); nbx, nby = int(bx + 10*np.cos(a2)), int(by + 10*np.sin(a2))
                    if not thin_drop: cv2.line(img, (bx, by), (nbx, nby), 255, 2)
                    bx, by = nbx, nby
    fov = np.zeros((S, S), np.uint8); cv2.circle(fov, (S//2, S//2), S//2-10, 1, -1)
    return (img > 0) & (fov > 0)
P3 = INP/'pc03-fives-gpu'/'pc03_outputs'; ch = P3/'chunk00'
for d in ['M2/binary_vessel/raw_binary', 'M2/optic_disc_cup/raw']: (ch/d).mkdir(parents=True)
DS = INP/'fives'; (DS/'train'/'Original').mkdir(parents=True); (DS/'train'/'Ground truth').mkdir(parents=True)
files, mets, crops, m1 = [], [], [], []
for i in range(N):
    uid = f'tr_{i}_A'; L = 10 + 50*i/(N-1); man = tree(i, False); am = tree(i, True)
    k = 1 if L > 35 else 2; am = cv2.erode(am.astype(np.uint8), np.ones((k+1, k+1), np.uint8)) > 0
    cv2.imwrite(str(ch/'M2/binary_vessel/raw_binary'/f'{uid}.png'), am.astype(np.uint8)*255)
    disc = np.zeros((S, S, 3), np.uint8); cv2.circle(disc, (820, 600), 70, (0, 0, 255), -1); cv2.circle(disc, (820, 600), 30, (255, 0, 255), -1)
    cv2.imwrite(str(ch/'M2/optic_disc_cup/raw'/f'{uid}.png'), disc)
    cv2.imwrite(str(DS/'train'/'Original'/f'{i}_A.png'), np.full((S, S, 3), 80, np.uint8)); cv2.imwrite(str(DS/'train'/'Ground truth'/f'{i}_A.png'), man.astype(np.uint8)*255)
    files.append({'path': str(DS/'train'/'Original'/f'{i}_A.png'), 'file': f'{i}_A.png', 'split': 'train', 'uid': uid, 'category': 'ADGN'[i % 4], 'gt_path': str(DS/'train'/'Ground truth'/f'{i}_A.png')})
    tp = np.count_nonzero(am & man); fp = np.count_nonzero(am & ~man); fn = np.count_nonzero(~am & man)
    lin = np.exp(-3 + 0.03*L + rng.normal(0, 0.05, 3))
    mets.append({'uid': uid, 'file': f'{i}_A.png', 'split': 'train', 'category': 'ADGN'[i % 4], 'dice': 2*tp/(2*tp+fp+fn), 'sens': tp/(tp+fn), 'spec': 0.998, 'vd_am': am.mean(), 'vd_man': man.mean(), 'fd_am': 1.4, 'fd_man': 1.45,
                 'L': L, 'a': 25 + rng.normal(0, 3), 'b': 30 + rng.normal(0, 3), 'lin_r': lin[0], 'lin_g': lin[1], 'lin_b': lin[2], 'bg_frac': 0.5})
    crops.append({'Name': f'{uid}.png', 'Scale_resolution': 11.0}); m1.append({'Name': f'{uid}.png', 'Prediction': int(i == 3)*2})
pd.DataFrame(files).to_csv(P3/'fives_files.csv', index=False); pd.DataFrame(mets).to_csv(P3/'fives_metrics.csv', index=False)
pd.DataFrame(crops).to_csv(ch/'crop_info.csv', index=False); pd.DataFrame(m1).to_csv(ch/'results_ensemble.csv', index=False)
P1 = INP/'pc01-pilot-gpu'/'pc01_outputs'; P1.mkdir(parents=True)
json.dump({'pca_components': [[-0.6601, -0.7512]], 'pca_mean': [32.25, 48.57], 'rps_sd': 12.18, 'E_logT': [-0.7324, -0.3186, 0.6757]}, open(P1/'calibration.json', 'w'))
json.dump({k: {'m_rep': v} for k, v in [('vessel_density', 0.001492), ('fractal_dimension', 0.00403), ('mean_width', 1.52672)]}, open(P1/'margins.json', 'w'))
fp_stub = types.ModuleType('fundus_prep'); fp_stub.imread = lambda p: cv2.imread(p)[..., ::-1]
fp_stub.process_without_gb = lambda img, lab, *a: (img, None, None, lab, None)
sys.modules['fundus_prep'] = fp_stub
g = globals(); t0 = time.time()
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{INP}'").replace("WORK = '/kaggle/working'", f"WORK = '{WORK}'").replace("sys.path.insert(0, AM+'/M0_Preprocess'); import fundus_prep as FP", "import fundus_prep as FP")
    exec(c, g)
D = g['D']; BA = g['BA'].set_index('feature'); REG = g['REG']
print('\nCHECKS (minutes', round((time.time()-t0)/60, 1), ')')
print('M3 rows per kind:', g['FE'].groupby('kind').size().to_dict(), '| VD bias (expect < 0):', round(BA.loc['vessel_density', 'bias'], 5), '| FD bias (expect < 0):', round(BA.loc['fractal_dimension', 'bias'], 5))
print('VD error slope on L* per SD (expect > 0):', REG[(REG.outcome == 'err_vessel_density') & (REG.appearance == 'L')][['beta_per_SD_adj_category', 'lo', 'hi']].round(5).to_dict('records'))
print('manual VD from M3 vs direct mean of manual mask (corr):', round(float(np.corrcoef(D.Vessel_density_man, D.vd_man)[0, 1]), 3))
