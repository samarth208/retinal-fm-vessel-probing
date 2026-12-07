"""Mock test of PC12 cells 2-4 with known answers.
Truth: three image-size groups share one field of view (disc diameter = 0.12 of the FOV diameter); a fourth small group ('951x874', young)
is zoomed (disc 0.18 of FOV). Standardized-grid arteriolar width narrows with age (-0.1 per 10 y); AutoMorph units = grid width x SR, with SR
small for the young group, so in AutoMorph units age looks positive. Expected: ratio about 1.0 for same-field groups and about 1.5 for the
zoomed group; AutoMorph-unit age coefficient positive with all images, about negative-proportional when excluding the small group or adjusting
for group; grid-unit age coefficient about -0.1 throughout. FIVES: SR spread printed."""
import json, os, pathlib, shutil, sys, time
import numpy as np, pandas as pd, cv2
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb = json.load(open(ROOT/'notebooks'/'pc12_scale_checks_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc12'); shutil.rmtree(M, ignore_errors=True); M.mkdir()
rng = np.random.default_rng(0)
G = [('Canon CR', (2984, 2304), 140, 0.12, 60, 200), ('Canon CR', (240, 188), 115, 0.12, 56, 150), ('NIKON NF5050', (267, 206), 120, 0.12, 54, 150), ('Canon CR', (951, 874), 42, 0.18, 22, 40)]
ids, cam, size, rad, drel, age = [], [], [], [], [], []
k = 0
for c, sz, r, d, a, n in G:
    for _ in range(n): ids.append(f'img{k:05d}'); cam.append(c); size.append(sz); rad.append(r + rng.integers(-2, 3)); drel.append(d*(1 + rng.normal(0, .05))); age.append(np.clip(a + rng.normal(0, 8), 18, 90)); k += 1
N = len(ids); rad = np.array(rad, float); age = np.array(age); SR = 8*2*rad/912
ana = pd.DataFrame({'image_id': ids, 'patient_id': [f'p{i}' for i in range(N)], 'camera': cam})
labels = pd.DataFrame({'image_id': ids, 'patient_age': age.round(), 'patient_sex': rng.choice([1, 2], N), 'diabetes': rng.choice(['yes', 'no'], N),
                       'diabetic_retinopathy': rng.choice([0, 1], N, p=[.85, .15]), 'comorbidities': rng.choice(['hypertension', '0'], N)})
g912 = 4.6 - 0.1*age/10 + rng.normal(0, .1, N)
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
Yo = pd.DataFrame({'vessel_density': 0.08, 'fractal_dimension': 1.4, 'mean_width': g912*SR*1.1, 'arteriolar_width': g912*SR, 'venular_width': g912*SR*1.12}, index=pd.Index(ids, name='image_id'))
MARG = {kk: {'m_rep': 1.0, 'sd_between': 1.0, 'bounds': (-1e9, 1e9)} for kk in list(PRIM) + ['arteriolar_tortuosity']}
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
def base_id(n): return stem(n).split('__')[0]
def variant(n):
    s = stem(n); return s.split('__')[1] if '__' in s else 'orig'
ch = M/'pb02v3'/'pb02_outputs'/'chunk00'; (ch/'M0').mkdir(parents=True); (ch/'M2'/'optic_disc_cup'/'raw').mkdir(parents=True)
IMG = M/'brset'/'fundus_photos'; IMG.mkdir(parents=True)
pd.DataFrame({'Name': [f'{i}.png' for i in ids], 'centre_w': 0, 'centre_h': 0, 'radius': rad, 'Scale': 0, 'Scale_resolution': SR}).to_csv(ch/'M0'/'crop_info.csv', index=False)
for i, iid in enumerate(ids):
    s_ = int(2*rad[i]); m = np.zeros((s_, s_), np.uint8); cv2.circle(m, (s_//3, s_//2), int(drel[i]*s_/2), 255, -1)
    if i == 5: m[:] = 0
    Image.fromarray(m).save(ch/'M2'/'optic_disc_cup'/'raw'/f'{iid}.png'); Image.fromarray(np.zeros((size[i][1], size[i][0], 3), np.uint8)).save(IMG/f'{iid}.jpg')
P3 = M/'pc03'/'pc03_outputs'/'chunk00'; P3.mkdir(parents=True); u = [f'tr_{j}_N' for j in range(50)]
pd.DataFrame({'Name': [f'{x}.png' for x in u], 'radius': 1000 + rng.normal(0, 5, 50), 'Scale_resolution': 17.5 + rng.normal(0, .1, 50)}).to_csv(P3/'crop_info.csv', index=False)
(M/'pc10'/'pc10_outputs').mkdir(parents=True); pd.DataFrame({'rps': rng.normal(20, 10, 50), 'L': rng.normal(25, 8, 50)}, index=pd.Index(u, name='uid')).to_csv(M/'pc10'/'pc10_outputs'/'fives_c_per_image.csv')
OUT = M/'out'; OUT.mkdir()
g = dict(__name__='__main__', ana=ana, labels=labels, Yo=Yo, MARG=MARG, PRIM=PRIM, stem=stem, base_id=base_id, variant=variant, OUT=OUT, T_START=time.time(), IMAGES_DIR=str(IMG),
         os=os, sys=sys, json=json, time=time, glob=__import__('glob'), pathlib=pathlib, np=np, pd=pd, Image=Image)
for c in cells[1:]: exec(c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('range(2000)', 'range(200)'), g)
R = g['RES']; print('\nCHECKS (arteriolar age coefficient; truth in grid units -0.1 per 10 y):')
print(R[(R.target == 'arteriolar_width') & (R.covariate == 'age10')][['unit', 'model', 'n', 'beta', 'lo', 'hi']].round(4).to_string(index=False))
