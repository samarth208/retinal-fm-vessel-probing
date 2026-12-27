"""Mock test of pd00 on an invented dataset with known counts (no real data)."""
import re, json, pathlib, shutil, tempfile, contextlib, io
import numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd00_feasibility_counts_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
M = pathlib.Path(tempfile.mkdtemp()); rng = np.random.default_rng(1); N = 9000
G = [('Canon CR', (2984, 2304)), ('Canon CR', (2390, 1880)), ('NIKON NF5050', (2672, 2056)), ('Canon CR', (951, 874))]
g = rng.choice(4, N, p=[.35, .35, .27, .03]); pid = rng.integers(0, 6000, N)
idx = pd.DataFrame({'image_id': [f'img{i:05d}' for i in range(N)], 'patient_id': pid, 'camera': [G[k][0] for k in g], 'quality': np.where(rng.random(N) < .9, 'Adequate', 'Inadequate')})
age = np.where(g == 3, rng.normal(22, 6, N), rng.normal(58, 14, N)).clip(5, 95).round(); age[rng.random(N) < .2] = np.nan
lab = pd.DataFrame({'image_id': idx.image_id, 'patient_age': age, 'patient_sex': rng.choice([1, 2], N), 'diabetes': rng.choice(['yes', 'no', ''], N), 'diabetic_retinopathy': rng.choice([0, 1], N), 'comorbidities': rng.choice(['hypertension', '0', None], N)})
(M/'b'/'fundus_photos').mkdir(parents=True); idx.to_csv(M/'b'/'brset_index.csv', index=False); lab.to_csv(M/'b'/'labels_brset.csv', index=False)
sup = idx[idx.quality == 'Adequate'].sample(n=6000, random_state=2026).reset_index(drop=True); szs = dict(zip(idx.image_id, g))
tiny = {}
for i in sup.image_id:
    k = szs[i]
    if k not in tiny:
        b = io.BytesIO(); Image.new('L', G[k][1]).save(b, 'JPEG', quality=10); tiny[k] = b.getvalue()
    (M/'b'/'fundus_photos'/f'{i}.jpg').write_bytes(tiny[k])
f = sup.image_id[:2500]; a = M/'p'/'pb02c_outputs'; a.mkdir(parents=True)
pd.DataFrame({'Name': [f'{x}.png' for x in f[5:]]}).to_csv(a/'ALL_Macular_Features.csv', index=False)
pd.DataFrame({'Name': [f'{x}.png' for x in f], 'Prediction': [2 if 10 <= j < 80 else 0 for j in range(2500)]}).to_csv(a/'ALL_results_ensemble.csv', index=False)
ns = {}
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace("'/kaggle/working/pd00_outputs'", f"'{M}/out'")
    if 'FIRST5 =' in c: c = re.sub(r'FIRST5 = .*', f'FIRST5 = {list(f[:5])}', c)
    exec(c, ns)
# independent truth
L = lab.set_index('image_id'); ok = L.patient_age.notna() & L.diabetes.isin(['yes', 'no']) & L.comorbidities.notna()
h = sup.iloc[2500:]; h = h[~h.patient_id.isin(set(sup.patient_id[:2500]))]; p = sup.iloc[80:2500].image_id.tolist() + sup.iloc[5:10].image_id.tolist()
hc = [i for i in h.image_id if ok[i]]; pc = [i for i in p if ok[i]]
assert len(ns['held']) == len(h) and len(ns['p1']) == len(p) == 2425
assert ns['c1'] == len(pc) and ns['res']['heldout']['complete_images'] == len(hc)
assert ns['res']['heldout']['lowres_images'] == sum(szs[i] == 3 for i in hc)
assert ns['res']['R6_pooled']['images'] == sum(szs[i] == 0 for i in hc + pc)
pt = dict(zip(idx.image_id, idx.patient_id)); el = {pt[i] for i in hc + pc if szs[i] == 0}
assert ns['res']['r1_free'] == sum(szs[i] == 0 and pt[i] not in el for i in p)
assert ns['n'] == len({pt[i] for i in hc if szs[i] == 3})
print('\nMOCK TEST PASSED: all counts match the independent truth'); shutil.rmtree(M, ignore_errors=True)
