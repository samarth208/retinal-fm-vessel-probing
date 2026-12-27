"""Builds notebooks/pd00_feasibility_counts_cpu.ipynb. Counts only: BRSET metadata and image sizes. AutoMorph is not run and no
vessel measurement of any held-out image exists or is read. Paper 1 outputs are used only to rebuild the list of its 2,425 images."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Cell 1 - rebuild the Paper 1 set (2,425) and the held-out set. No AutoMorph run, no new measurements.
import os, sys, glob, pathlib, json
import numpy as np, pandas as pd
from PIL import Image
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pd00_outputs'); OUT.mkdir(parents=True, exist_ok=True)
FIRST5 = []  # five image IDs of the Paper 1 sample order; left out here because of the BRSET data use agreement
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__)
IMAGES_DIR = glob.glob(INP+'/**/fundus_photos', recursive=True)[0]
idx = pd.read_csv(glob.glob(INP+'/**/brset_index.csv', recursive=True)[0]).reset_index(drop=True)
adequate = idx[idx['quality'].astype(str).str.lower().str.startswith('adequate')]
superset = adequate.sample(n=6000, random_state=2026).reset_index(drop=True)
assert list(superset.image_id[:5]) == FIRST5, 'superset order differs from Paper 1'
base_id = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0].split('__')[0]
A = sorted(glob.glob(INP+'/**/pb02c_outputs', recursive=True)); assert A, 'attach the Paper 1 inputs (copy the pc12 notebook)'
have = set(pd.concat([pd.read_csv(a+'/ALL_Macular_Features.csv', usecols=['Name']) for a in A]).Name.map(base_id))
qq = pd.concat([pd.read_csv(a+'/ALL_results_ensemble.csv', usecols=['Name', 'Prediction']) for a in A])
reject = set(qq[qq.Prediction.astype(int) == 2].Name.map(base_id))
first = superset.iloc[:2500]; rest = superset.iloc[2500:]
p1 = first[~first.image_id.isin(reject) & first.image_id.isin(have)].copy()
held = rest[~rest.patient_id.isin(set(first.patient_id))].copy()
p1['set'] = 'paper1'; held['set'] = 'heldout'
assert not set(held.patient_id) & set(first.patient_id)
D = pd.concat([p1, held], ignore_index=True)
print('Paper 1 set', len(p1), '(expected 2425) | held-out', len(held), 'of', len(rest), 'images,', held.patient_id.nunique(), 'patients')
print('held-out counts are before AutoMorph quality rejection (Paper 1 lost', len(first) - len(p1), 'of 2,500)')
labels = None
for p in sorted(glob.glob(INP+'/**/labels*.csv', recursive=True)):
    t = pd.read_csv(p)
    if {'patient_age', 'image_id'} <= set(t.columns): labels = t.set_index('image_id'); break
assert labels is not None, 'BRSET labels file not found'
'''
C2 = r'''# Cell 2 - covariates coded exactly as in Paper 1 (PC08), image size from the file header
ids = D.image_id
def col(n): return ids.map(labels[n]) if n in labels.columns else pd.Series(np.nan, index=D.index)
D['age'] = pd.to_numeric(col('patient_age'), errors='coerce').values
sx = pd.to_numeric(col('patient_sex'), errors='coerce'); D['female'] = np.where(sx.isna(), np.nan, (sx == 2).astype(float))
d = col('diabetes').astype(str).str.strip().str.lower()
D['diabetes'] = d.map(lambda s: 1.0 if s in ('yes','1','1.0','true','sim') else (0.0 if s in ('no','0','0.0','false','nao','não') else np.nan)).values
if 'diabetic_retinopathy' in labels.columns: dr = pd.to_numeric(col('diabetic_retinopathy'), errors='coerce')
else:
    r_ = pd.to_numeric(col('DR_ICDR'), errors='coerce'); dr = (r_ > 0).where(r_.notna())
D['any_dr'] = dr.astype(float).values
cm = col('comorbidities'); cs = cm.astype(str).str.strip()
D['hypertension'] = np.where(cm.isna() | cs.isin(['', 'nan', 'None']), np.nan, cs.str.lower().str.contains('hypertension').astype(float))
COV = ['age', 'female', 'diabetes', 'any_dr', 'hypertension']; D['cc'] = D[COV].notna().all(axis=1)
def isz(i):
    try:
        with Image.open(os.path.join(IMAGES_DIR, i + '.jpg')) as im: return '%dx%d' % im.size
    except Exception: return 'NA'
D['size'] = [isz(i) for i in ids]
D['cam'] = np.where(D.camera.astype(str).str.upper().str.contains('NIKON'), 'Nikon', 'Canon'); D['grp'] = D.cam + ' ' + D['size']
S = lambda n: '<5' if 0 < n < 5 else str(int(n))   # small cells are masked: aggregates only
assert (D['size'] != 'NA').all(), 'unreadable image headers'
c1 = int(D[D.set == 'paper1'].cc.sum()); print('Paper 1 complete cases', c1, '(expected 1212)')
print('\nmissing by covariate (images):'); print(D.groupby('set')[COV].agg(lambda s: int(s.isna().sum())).to_string())
rows = []
for (s, g), x in D.groupby(['set', 'grp']):
    a = x[x.cc]; big = len(a) >= 5
    rows.append({'set': s, 'group': g, 'images': S(len(x)), 'patients': S(x.patient_id.nunique()), 'complete_images': S(len(a)), 'complete_patients': S(a.patient_id.nunique()),
                 'age_mean': round(a.age.mean(), 1) if big else '', 'age_sd': round(a.age.std(), 1) if big else '',
                 'age_p5': round(a.age.quantile(.05)) if big else '', 'age_p95': round(a.age.quantile(.95)) if big else ''})
T = pd.DataFrame(rows); T.to_csv(OUT/'group_counts.csv', index=False); print('\ncamera x image-size groups (ages: complete cases):'); print(T.to_string(index=False))
'''
C3 = r'''# Cell 3 - the counts the protocol depends on
LOW, REF = 'Canon 951x874', 'Canon 2984x2304'; res = {}
for s, x in D[D.cc].groupby('set'):
    lo, ot = x[x.grp == LOW], x[(x.cam == 'Canon') & (x.grp != LOW)]
    res[s] = {'complete_images': len(x), 'complete_patients': x.patient_id.nunique(), 'lowres_images': len(lo), 'lowres_patients': lo.patient_id.nunique()}
    print(f"\n{s}: complete cases {len(x)} images, {x.patient_id.nunique()} patients | {LOW}: {S(len(lo))} images, {S(lo.patient_id.nunique())} patients")
    if len(lo) >= 5:
        a, b = lo.age.quantile([.05, .95]); print(f'  low-resolution ages 5th to 95th percentile {a:.0f} to {b:.0f}; other Canon images in that range: {S(ot.age.between(a, b).sum())} of {len(ot)}')
        bins = [0, 20, 30, 40, 50, 60, 70, 200]; lab_ = ['<20', '20s', '30s', '40s', '50s', '60s', '70+']
        print(pd.DataFrame({'low-res': pd.cut(lo.age, bins, right=False, labels=lab_).value_counts(sort=False).map(S), 'other Canon': pd.cut(ot.age, bins, right=False, labels=lab_).value_counts(sort=False).map(S)}).T.to_string())
R = D[D.cc & (D.grp == REF)]
print('\nR6 candidates (largest Canon group, complete cases), and the largest reachable age gap by share of low-resolution copies:')
for name, x in (('paper1', R[R.set == 'paper1']), ('heldout', R[R.set == 'heldout']), ('pooled', R)):
    a = np.sort(x.age.values); g = {}
    for q in (.05, .10, .25):
        k = int(round(q*len(a))); g[f'{q:.0%}'] = round(float(a[k:].mean() - a[:k].mean()), 1) if k >= 1 else None
    res['R6_'+name] = {'images': len(x), 'patients': int(x.patient_id.nunique()), 'max_gap': g}; print(' ', name, res['R6_'+name], f'| age mean {a.mean():.1f} SD {a.std(ddof=1):.1f}' if len(a) > 1 else '')
z = D[(D.set == 'paper1') & (D.grp == REF)]; full = set(R.patient_id); free = z[~z.patient_id.isin(full)]
top = max(0, 300 - len(free)); res['r1_free'] = len(free)
print('\nR1 sample (300 images; patients with no R6-eligible image are used first):', S(len(free)), 'images available,', S(free.patient_id.nunique()), 'patients | still to draw from R6-eligible patients:', S(top), 'images')
print('  R6 pooled patients left if each of those images removes one patient:', R.patient_id.nunique() - top, 'of', R.patient_id.nunique())
n = res['heldout']['lowres_patients'] if 'heldout' in res else 0
print('\nDECISION INPUTS'); print('  R3: held-out low-resolution patients with complete data', S(n), '-> rule needs at least 30 patients:', 'met' if n >= 30 else 'NOT met')
print('  R6: pooled complete cases', res['R6_pooled']['images'], 'images,', res['R6_pooled']['patients'], 'patients, before removing R1 patients | a gap of 25 years at a 10% share is', 'reachable' if (res['R6_pooled']['max_gap']['10%'] or 0) >= 25 else 'NOT reachable')
print('No AutoMorph output of any held-out image was created or read.')
'''
def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd00: feasibility counts for Paper 2 (metadata and image sizes only, CPU)\n', 'Counts images, patients, complete cases and age overlap before the protocol is frozen. AutoMorph is not run.']}] + [cell(c) for c in (C1, C2, C3)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT/'notebooks'/'pd00_feasibility_counts_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
