"""Builds notebooks/pd01_freeze_cpu.ipynb: margins, bounds, scale and disc factors from Paper 1 outputs, and the R1, R6 and held-out image lists."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Inputs and sample lists
import os, sys, json, pathlib
import numpy as np, pandas as pd
from PIL import Image
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pd01_outputs'); OUT.mkdir(parents=True, exist_ok=True)
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__)
WANT = {'fundus_photos', 'pb02c_outputs', 'pb02crel_outputs', 'pb02_outputs', 'pb02rel_outputs'}
found = {k: [] for k in WANT}; csvs = []
for root, dirs, files in os.walk(INP):
    hit = [d for d in dirs if d in WANT]
    for d in hit: found[d].append(os.path.join(root, d))
    dirs[:] = [d for d in dirs if d not in WANT and not d.startswith(('chunk', 's1_', 's2_', 'f0_', 'f1_', 'M0', 'M1', 'M2', 'M3'))]
    csvs += [os.path.join(root, f) for f in files if f.endswith('.csv')]
print({k: len(v) for k, v in found.items()})
IMAGES_DIR = found['fundus_photos'][0]
stem = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]
base_id = lambda n: stem(n).split('__')[0]
variant = lambda n: stem(n).split('__')[1] if '__' in stem(n) else 'orig'
idx = pd.read_csv([p for p in csvs if p.endswith('brset_index.csv')][0]).reset_index(drop=True)
adequate = idx[idx['quality'].astype(str).str.lower().str.startswith('adequate')]
superset = adequate.sample(n=6000, random_state=2026).reset_index(drop=True)
first, rest = superset.iloc[:2500], superset.iloc[2500:]
feat = pd.concat([pd.read_csv(p + '/ALL_Macular_Features.csv') for p in found['pb02c_outputs']], ignore_index=True)
qual = pd.concat([pd.read_csv(p + '/ALL_results_ensemble.csv') for p in found['pb02c_outputs']], ignore_index=True)
feat = feat.assign(image_id=feat.Name.map(base_id)).drop_duplicates('image_id').set_index('image_id')
reject = set(qual[qual.Prediction.astype(int) == 2].Name.map(base_id))
p1 = first[~first.image_id.isin(reject) & first.image_id.isin(feat.index)].reset_index(drop=True)
held = rest[~rest.patient_id.isin(set(first.patient_id))].reset_index(drop=True)
print('Paper 1 set', len(p1), '| held-out', len(held), 'images', held.patient_id.nunique(), 'patients')
assert len(p1) == 2425 and len(held) == 2971, 'sets differ from the protocol'
labels = next(t.set_index('image_id') for t in (pd.read_csv(p) for p in csvs if os.path.basename(p).startswith('labels')) if {'patient_age', 'image_id'} <= set(t.columns))
def covariates(d):
    col = lambda n: d.image_id.map(labels[n]) if n in labels.columns else pd.Series(np.nan, index=d.index)
    d['age'] = pd.to_numeric(col('patient_age'), errors='coerce')
    s = pd.to_numeric(col('patient_sex'), errors='coerce'); d['female'] = (s == 2).astype(float).where(s.notna())
    d['diabetes'] = col('diabetes').astype(str).str.strip().str.lower().map(lambda v: 1. if v in ('yes', '1', '1.0', 'true', 'sim') else 0. if v in ('no', '0', '0.0', 'false', 'nao', 'não') else np.nan)
    if 'diabetic_retinopathy' in labels.columns: r = pd.to_numeric(col('diabetic_retinopathy'), errors='coerce')
    else: g = pd.to_numeric(col('DR_ICDR'), errors='coerce'); r = (g > 0).where(g.notna())
    d['any_dr'] = r.astype(float)
    c = col('comorbidities'); t = c.astype(str).str.strip(); d['hypertension'] = t.str.lower().str.contains('hypertension').astype(float).where(~(c.isna() | t.isin(['', 'nan', 'None'])))
    d['complete'] = d[['age', 'female', 'diabetes', 'any_dr', 'hypertension']].notna().all(axis=1)
    def size(i):
        with Image.open(os.path.join(IMAGES_DIR, i + '.jpg')) as im: return '%dx%d' % im.size
    d['size'] = [size(i) for i in d.image_id]
    d['nikon'] = d.camera.astype(str).str.upper().str.contains('NIKON').astype(float)
    d['grp'] = np.where(d.nikon == 1, 'Nikon ', 'Canon ') + d['size']
    return d
p1, held = covariates(p1), covariates(held)
REF = 'Canon 2984x2304'
'''
C2 = r'''# Crop size, S880 scale and disc factors (Paper 1 set only)
def crop_table(dirs):
    t = pd.concat([pd.read_csv(os.path.join(d, c, 'M0', 'crop_info.csv')) for d in dirs for c in sorted(os.listdir(d)) if os.path.exists(os.path.join(d, c, 'M0', 'crop_info.csv'))], ignore_index=True)
    return t.assign(image_id=t.Name.map(base_id), cond=t.Name.map(variant)).drop_duplicates(['image_id', 'cond'])
crop = crop_table(found['pb02_outputs']); crop = crop[crop.cond == 'orig'].set_index('image_id').reindex(p1.image_id)
p1['crop'], p1['SR'] = 2*crop.radius.values, crop.Scale_resolution.values
assert np.allclose(p1.SR, 8*p1.crop/912), 'scale factor differs from the code reading'
discs = {}
for d in found['pb02_outputs']:
    for c in sorted(os.listdir(d)):
        q = os.path.join(d, c, 'M2', 'optic_disc_cup', 'raw')
        if os.path.isdir(q): discs.update({stem(f): os.path.join(q, f) for f in os.listdir(q)})
def disc_rel(i):
    if i not in discs: return np.nan
    m = np.array(Image.open(discs[i]).convert('L')) > 0; r = 2*np.sqrt(m.sum()/np.pi)/max(m.shape); return r if 0.04 <= r <= 0.40 else np.nan
p1['disc_px'] = np.array([disc_rel(i) for i in p1.image_id])*p1.crop
g = p1.groupby('grp').agg(n=('image_id', 'size'), crop=('crop', 'median'), n_disc=('disc_px', 'count'), disc_px=('disc_px', 'median'))
g['px_mm'] = np.where(g.n >= 30, 0.008*g.disc_px[REF]/g.disc_px, 0.008*g.crop[REF]/g.crop)
g['rule'] = np.where(g.n >= 30, 'disc', 'image size'); g['px_mm_size_only'] = 0.008*g.crop[REF]/g.crop
print(g.round(5).to_string())
S880 = float(880/g.crop[REF]); LOW = float(g.crop['Canon 951x874'])
print('S880 scale', round(S880, 6), '| median crop of the 951x874 group', LOW)
'''
C3 = r'''# Bounds and repeatability margins, widths in grid units
PRIM = {'vessel_density': 'Vessel_density', 'fractal_dimension': 'Fractal_dimension', 'mean_width': 'Average_width', 'arteriolar_width': 'Artery_Average_width', 'venular_width': 'Vein_Average_width'}
WID = ['mean_width', 'arteriolar_width', 'venular_width']
Y = pd.DataFrame({k: pd.to_numeric(p1.image_id.map(feat[c]), errors='coerce') for k, c in PRIM.items()})
rel = pd.concat([pd.read_csv(p + '/ALL_Macular_Features.csv') for p in found['pb02crel_outputs']], ignore_index=True)
rel = rel.assign(image_id=rel.Name.map(base_id), cond=rel.Name.map(variant)).drop_duplicates(['image_id', 'cond']).set_index(['image_id', 'cond'])
rc = crop_table(found['pb02rel_outputs']).set_index(['image_id', 'cond']).Scale_resolution.reindex(rel.index)
print('repeatability rows', len(rel), '| with a scale factor', int(rc.notna().sum()))
def freeze(y, r):
    med = y.median(); mad = (y - med).abs().median(); lo, hi = med - 5*1.4826*mad, med + 5*1.4826*mad
    w = r.where(r.between(lo, hi)).unstack('cond'); d = pd.concat([(w[v] - w['orig']).dropna() for v in ('reenc', 'hflip', 'rot3')])
    return {'lo': float(lo), 'hi': float(hi), 'm_rep': float(d.std(ddof=1)/np.sqrt(2)), 'n_diffs': int(len(d)), 'sd_between': float(y[y.between(lo, hi)].std())}
AU, GRID = {}, {}
for k, c in PRIM.items():
    r = pd.to_numeric(rel[c], errors='coerce'); AU[k] = freeze(Y[k], r); GRID[k] = freeze(Y[k]/p1.SR, r/rc) if k in WID else AU[k]
print('AutoMorph units (check against Paper 1):\n', pd.DataFrame(AU).T.round(6).to_string()); print('used in Paper 2 (widths in grid units):\n', pd.DataFrame(GRID).T.round(6).to_string())
for k, v in {'vessel_density': 0.001492, 'fractal_dimension': 0.00403, 'mean_width': 1.52672, 'arteriolar_width': 2.530238, 'venular_width': 2.763266}.items():
    assert abs(AU[k]['m_rep']/v - 1) < 1e-3, (k, AU[k]['m_rep'], v)
'''
C4 = r'''# R1 sample, R6 set and held-out list
elig = pd.concat([p1.assign(set='paper1'), held.assign(set='heldout')], ignore_index=True); elig = elig[(elig.grp == REF) & elig.complete]
pool = p1[(p1.grp == REF) & Y.notna().all(axis=1).values]
free = pool[~pool.patient_id.isin(set(elig.patient_id))]; other = pool[pool.patient_id.isin(set(elig.patient_id))]
r1 = free.sample(n=min(300, len(free)), random_state=2027)
if len(r1) < 300: r1 = pd.concat([r1, other.sample(n=300 - len(r1), random_state=2027)])
r1 = r1.reset_index(drop=True); r6 = elig[~elig.patient_id.isin(set(r1.patient_id))].reset_index(drop=True)
assert len(r1) == 300 and r1.image_id.is_unique and not set(r1.patient_id) & set(r6.patient_id)
print('R1', len(r1), 'images', r1.patient_id.nunique(), 'patients | from patients outside R6:', int(r1.image_id.isin(free.image_id).sum()))
print('R6', len(r6), 'images', r6.patient_id.nunique(), 'patients |', r6.groupby('set').agg(images=('image_id', 'size'), patients=('patient_id', 'nunique')).to_dict('index'))
keep = ['image_id', 'patient_id', 'camera', 'size', 'grp', 'nikon', 'age', 'female', 'diabetes', 'any_dr', 'hypertension', 'complete']
r1[keep].to_csv(OUT/'r1_sample.csv', index=False); r6[keep + ['set']].to_csv(OUT/'r6_set.csv', index=False)
held[keep].to_csv(OUT/'heldout.csv', index=False); p1[keep + ['crop', 'SR', 'disc_px']].to_csv(OUT/'paper1_set.csv', index=False)
json.dump({'S880': S880, 'S18': 0.18, 'groups': g.reset_index().to_dict('records'), 'margins': GRID, 'margins_au': AU}, open(OUT/'freeze.json', 'w'), indent=1)
print('written', sorted(os.listdir(OUT)), '(image lists stay on Kaggle)')
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd01: frozen quantities and image lists (CPU)\n', 'Uses Paper 1 outputs and BRSET metadata. No image is altered and AutoMorph is not run.']}] + [code(c) for c in (C1, C2, C3, C4)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT/'notebooks'/'pd01_freeze_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
