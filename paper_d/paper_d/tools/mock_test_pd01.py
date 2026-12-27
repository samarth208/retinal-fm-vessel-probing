"""Mock test of pd01 on invented inputs with known scale, disc factors and margins."""
import io, json, pathlib, shutil, tempfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd01_freeze_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
M = pathlib.Path(tempfile.mkdtemp()); rng = np.random.default_rng(3); N = 9000
G = [('Canon CR', (2984, 2304), 2896, .18), ('Canon CR', (2390, 1880), 2420, .17), ('NIKON NF5050', (2672, 2056), 2492, .165), ('Canon CR', (951, 874), 880, .15)]
k = rng.choice(4, N, p=[.33, .33, .3, .04]); ids = np.array([f'img{i:05d}' for i in range(N)])
idx = pd.DataFrame({'image_id': ids, 'patient_id': rng.integers(0, 6000, N), 'camera': [G[j][0] for j in k], 'quality': np.where(rng.random(N) < .9, 'Adequate', 'Inadequate')})
age = np.where(k == 3, 22, 58) + rng.normal(0, 8, N); age[rng.random(N) < .25] = np.nan
lab = pd.DataFrame({'image_id': ids, 'patient_age': age, 'patient_sex': rng.choice([1, 2], N), 'diabetes': rng.choice(['yes', 'no'], N), 'DR_ICDR': rng.choice([0, 1], N), 'comorbidities': rng.choice(['hypertension', '0'], N)})
b = M/'brset'; (b/'fundus_photos').mkdir(parents=True); idx.to_csv(b/'brset_index.csv', index=False); lab.to_csv(b/'labels_brset.csv', index=False)
sup = idx[idx.quality == 'Adequate'].sample(n=6000, random_state=2026).reset_index(drop=True); K = dict(zip(ids, k)); f = sup.iloc[:2500]
buf = {}
for j, (_, s, _, _) in enumerate(G): t = io.BytesIO(); Image.new('L', s).save(t, 'JPEG', quality=10); buf[j] = t.getvalue()
for i in sup.image_id: (b/'fundus_photos'/f'{i}.jpg').write_bytes(buf[K[i]])
seg = M/'seg'/'pb02_outputs'/'chunk00'; (seg/'M0').mkdir(parents=True); (seg/'M2/optic_disc_cup/raw').mkdir(parents=True)
crop = np.array([G[K[i]][2] for i in f.image_id]); SR = 8*crop/912
pd.DataFrame({'Name': f.image_id + '.png', 'radius': crop/2, 'Scale_resolution': SR}).to_csv(seg/'M0/crop_info.csv', index=False)
masks = {}
for j, g in enumerate(G):
    im = Image.new('L', (800, 800)); r = g[3]*400; ImageDraw.Draw(im).ellipse([400-r, 400-r, 400+r, 400+r], fill=255); t = io.BytesIO(); im.save(t, 'PNG'); masks[j] = t.getvalue()
for i in f.image_id: (seg/'M2/optic_disc_cup/raw'/f'{i}.png').write_bytes(masks[K[i]])
C = ['Vessel_density', 'Fractal_dimension', 'Average_width', 'Artery_Average_width', 'Vein_Average_width']
base = {'Vessel_density': (.08, .01), 'Fractal_dimension': (1.4, .04), 'Average_width': (4., .3), 'Artery_Average_width': (4.6, .5), 'Vein_Average_width': (5., .5)}
val = {c: rng.normal(*base[c], 2500) for c in C}; row = lambda v, s: {c: v[c]*(s if 'width' in c else 1) for c in C}
p = M/'feat'/'pb02c_outputs'; p.mkdir(parents=True); pd.DataFrame({'Name': f.image_id + '.png', **row(val, SR)}).to_csv(p/'ALL_Macular_Features.csv', index=False)
pd.DataFrame({'Name': f.image_id + '.png', 'Prediction': [2 if j < 75 else 0 for j in range(2500)]}).to_csv(p/'ALL_results_ensemble.csv', index=False)
sd = {'Vessel_density': .002, 'Fractal_dimension': .005, 'Average_width': .1, 'Artery_Average_width': .15, 'Vein_Average_width': .2}; R, CR = [], []
for v in ('', '__reenc', '__hflip', '__rot3'):
    sl = slice(75, 220); vv = {c: val[c][sl] + (rng.normal(0, sd[c], 145) if v else 0) for c in C}
    R.append(pd.DataFrame({'Name': f.image_id[sl] + v + '.png', **row(vv, SR[sl])})); CR.append(pd.DataFrame({'Name': f.image_id[sl] + v + '.png', 'radius': crop[sl]/2, 'Scale_resolution': SR[sl]}))
p = M/'rel'/'pb02crel_outputs'; p.mkdir(parents=True); pd.concat(R).to_csv(p/'ALL_Macular_Features.csv', index=False)
p = M/'seg'/'pb02rel_outputs'/'chunk00'/'M0'; p.mkdir(parents=True); pd.concat(CR).to_csv(p/'crop_info.csv', index=False)
ns = {}
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('/kaggle/working/pd01_outputs', f'{M}/out').replace('len(held) == 2971', 'len(held) > 0')
    if 'for k, v in {' in c: c = c[:c.index('for k, v in {')]
    exec(c, ns)
z = ns['GRID']; fz = json.load(open(M/'out/freeze.json')); gg = {r['grp']: r for r in fz['groups']}
for a, c in ns['PRIM'].items(): assert abs(z[a]['m_rep']/(sd[c]/2**.5) - 1) < .12, (a, z[a])
assert abs(fz['S880'] - 880/2896) < 1e-9
assert abs(gg['Canon 951x874']['px_mm'] / (.008*(.18*2896)/(.15*880)) - 1) < .01
q = pd.read_csv(M/'out/r1_sample.csv'); w = pd.read_csv(M/'out/r6_set.csv'); assert len(q) == 300 and not set(q.patient_id) & set(w.patient_id)
print('MOCK TEST PASSED'); shutil.rmtree(M, ignore_errors=True)
