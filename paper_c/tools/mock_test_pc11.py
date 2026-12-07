"""Mock test of PC11 cells 3-5 on synthetic data with known answers.
Truth: Nikon images have 1.5x larger crop radius; true anatomy has NO camera effect in 912-grid units, so the Nikon width coefficient in
AutoMorph units should be large and in 912-grid units about 0. Recoloured copies keep the P0 crop except 3 E15 copies (radius +2).
FIVES: reject depends on category only (glaucoma high), and RPS is higher in glaucoma -> unadjusted OR > 1, adjusted OR about 1.
AutoMorph full paths in the M1 Name column (as in PC03)."""
import json, os, pathlib, shutil, sys, time, types
import numpy as np, pandas as pd, cv2
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools')); import recolor as R
nb = json.load(open(ROOT/'notebooks'/'pc11_checks_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc11'); shutil.rmtree(M, ignore_errors=True); INP = M/'input'; WORK = M/'work'; WORK.mkdir(parents=True)
rng = np.random.default_rng(0); N = 400
ids = [f'img{i:05d}' for i in range(N)]; pids = [f'p{i//2}' for i in range(N)]; cam = np.where(rng.random(N) < 0.4, 'NIKON NF5050', 'Canon CR')
ana = pd.DataFrame({'image_id': ids, 'patient_id': pids, 'camera': cam}); age = rng.uniform(20, 85, N)
labels = pd.DataFrame({'image_id': ids, 'patient_age': age.round(), 'patient_sex': rng.choice([1, 2], N), 'diabetes': rng.choice(['yes', 'no'], N),
                       'diabetic_retinopathy': rng.choice([0, 1], N, p=[.8, .2]), 'comorbidities': rng.choice(['hypertension', '0', 'diabetes'], N)})
radius = np.where(cam == 'NIKON NF5050', 1200.0, 800.0) + rng.normal(0, 5, N).round(); SRv = 8*2*radius/912
w912 = {'mean_width': 7 + 0.1*age/10 + rng.normal(0, .5, N), 'arteriolar_width': 8 + 0.1*age/10 + rng.normal(0, .5, N), 'venular_width': 9 + 0.1*age/10 + rng.normal(0, .5, N)}
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
Yo = pd.DataFrame({'vessel_density': 0.08 + rng.normal(0, .01, N), 'fractal_dimension': 1.4 + rng.normal(0, .02, N), **{k: v*SRv for k, v in w912.items()}}, index=pd.Index(ids, name='image_id'))
MARG = {k: {'m_rep': 1.0, 'sd_between': float(Yo[k].std()), 'bounds': (-1e9, 1e9)} for k in PRIM}
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
def base_id(n): return stem(n).split('__')[0]
def variant(n):
    s = stem(n); return s.split('__')[1] if '__' in s else 'orig'
IMG = INP/'brset'/'fundus_photos'; IMG.mkdir(parents=True)
for i, iid in enumerate(ids[:20]): Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(IMG/f'{iid}.jpg')
def crop_df(names, rad): return pd.DataFrame({'Name': names, 'centre_w': 1000, 'centre_h': 1000, 'radius': rad, 'Scale': 2*np.asarray(rad)/912, 'Scale_resolution': 8*2*np.asarray(rad)/912})
for c in range(2):
    d = INP/'pb02v3'/'pb02_outputs'/f'chunk{c:02d}'/'M0'; d.mkdir(parents=True); sl = slice(c*200, (c+1)*200)
    crop_df([f'{i}.png' for i in ids[sl]], radius[sl]).to_csv(d/'crop_info.csv', index=False)
Bids = ids[:60]; P1 = INP/'pc01'/'pc01_outputs'
json.dump({'E_logT': [-0.7324, -0.3186, 0.6757]}, open((P1/'s1_chunk00'/'M0').mkdir(parents=True) or P1/'calibration.json', 'w'))
crop_df([f'{i}__P0.png' for i in Bids], radius[:60]).to_csv(P1/'s1_chunk00'/'M0'/'crop_info.csv', index=False)
CONDS = ['E05', 'E10', 'E15', 'EG', 'EH', 'NE', 'LY', 'MR']
for s in range(2):
    d = INP/f'pc04s{s}'/'pc04_outputs'/f'f{s}_chunk00'/'M0'; d.mkdir(parents=True); rows_n, rows_r = [], []
    for j, iid in enumerate(Bids[s::2]):
        for cnd in CONDS: rows_n.append(f'{iid}__{cnd}.png'); rows_r.append(radius[ids.index(iid)] + (2 if (cnd == 'E15' and j < (2 if s == 0 else 1)) else 0))
    crop_df(rows_n, rows_r).to_csv(d/'crop_info.csv', index=False)
# FIVES
NF = 200; cat = np.array(list('ADGN'))[np.arange(NF) % 4]; uids = [f'tr_{i}_{c}' for i, c in enumerate(cat)]
rps = np.where(cat == 'G', 30, 15) + rng.normal(0, 8, NF); preject = np.where(cat == 'G', 0.45, 0.08)
m1 = np.where(rng.random(NF) < preject, 2, rng.choice([0, 1], NF))
D10 = pd.DataFrame({'category': cat, 'rps': rps, 'L': 40 - 0.5*rps + rng.normal(0, 3, NF), 'proj_E': rng.normal(-2.5, .5, NF), 'dice': rng.uniform(.6, .9, NF), 'sens': rng.uniform(.5, .8, NF)}, index=pd.Index(uids, name='uid'))
(INP/'pc10'/'pc10_outputs').mkdir(parents=True); D10.to_csv(INP/'pc10'/'pc10_outputs'/'fives_c_per_image.csv')
P3 = INP/'pc03'/'pc03_outputs'; ch = P3/'chunk00'; (ch/'M2'/'binary_vessel'/'raw_binary').mkdir(parents=True)
pd.DataFrame({'Name': [f'/kaggle/working/am/images/{u}.png' for u in uids], 'Prediction': m1}).to_csv(ch/'results_ensemble.csv', index=False)
pd.DataFrame({'Name': [f'{u}.png' for u in uids], 'radius': 500}).to_csv(ch/'crop_info.csv', index=False)
FD = INP/'fives'; (FD/'train'/'Original').mkdir(parents=True); (FD/'train'/'Ground truth').mkdir(parents=True); files = []
yy, xx = np.mgrid[:300, :300]; fovm = (yy-150)**2 + (xx-150)**2 < 140**2
for i, u in enumerate(uids):
    if cat[i] != 'N': continue
    im = np.zeros((300, 300, 3), np.uint8); im[fovm] = (170, 80, 40); gt = np.zeros((300, 300), np.uint8); cv2.line(gt, (40, 150), (260, 150), 255, 6); cv2.line(gt, (150, 40), (150, 260), 255, 3)
    im[gt > 0] = (120, 40, 20); Image.fromarray(im).save(FD/'train'/'Original'/f'{i}_N.png'); Image.fromarray(gt).save(FD/'train'/'Ground truth'/f'{i}_N.png')
    am = gt.copy(); am[:, 148:153] = 0; Image.fromarray(am).save(ch/'M2'/'binary_vessel'/'raw_binary'/f'{u}.png')
    files.append({'path': str(FD/'train'/'Original'/f'{i}_N.png'), 'file': f'{i}_N.png', 'uid': u, 'category': 'N', 'gt_path': str(FD/'train'/'Ground truth'/f'{i}_N.png')})
pd.DataFrame(files).to_csv(P3/'fives_files.csv', index=False)
fp = types.ModuleType('fundus_prep'); fp.imread = lambda p: np.array(Image.open(p).convert('RGB'))
fp.process_without_gb = lambda img, lab, *a: (img, None, None, lab, None); sys.modules['fundus_prep'] = fp
OUT = M/'out'; OUT.mkdir(); T_START = time.time()
g = dict(__name__='__main__', ana=ana, labels=labels, Yo=Yo, MARG=MARG, PRIM=PRIM, stem=stem, base_id=base_id, variant=variant, OUT=OUT, T_START=T_START, IMAGES_DIR=str(IMG), WORK=WORK, R=R,
         os=os, sys=sys, json=json, time=time, glob=__import__('glob'), pathlib=pathlib, subprocess=__import__('subprocess'), np=np, pd=pd, Image=Image)
exec(cells[1], g); g['R_real'] = R
for c in cells[2:]:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{INP}'").replace('FP = get_fp()', 'import fundus_prep as FP').replace('range(2000)', 'range(300)')
    exec(c, g)
RES = g['RES']; OR = g['OR']
print('\nCHECKS')
print('Nikon coef, AutoMorph units (expect large +) vs 912-grid units (expect ~0):\n', RES[RES.covariate == 'nikon'][['target', 'unit', 'beta', 'lo', 'hi']].round(3).to_string(index=False))
print('FIVES OR on RPS: unadjusted (expect > 1) vs adjusted (expect ~1):', OR[OR.appearance == 'rps'][['model', 'OR_per_SD', 'lo', 'hi']].round(3).values.tolist())
import numpy as _n; _x = _n.random.default_rng(1).random((5, 5, 3)); print('helpers identical to recolor.py:', bool((g['R'].render(_x, [0.5, 0.7, 1.2]) == R.render(_x, [0.5, 0.7, 1.2])).all() and _n.allclose(g['R'].luminance(_x), R.luminance(_x)) and _n.allclose(g['R'].srgb_to_linear((_x*255).astype(_n.uint8)), R.srgb_to_linear((_x*255).astype(_n.uint8)))))
print('figure exists:', (OUT/'fig_example_fives.png').exists())
