"""Builds the Paper 4 replication analysis (protocol amendment 1, commit c50eb37).
pf09_replication_analysis_cpu.ipynb: ODIR-5K and DeepDRiD, primary, second named result, R1 to R5.
pf09b_brset_mbrset_10seeds_cpu.ipynb: BRSET and mBRSET rerun with the same 10 fold seeds (for the pooled secondary analysis).
pf09c_pooled_cpu.ipynb: pooled secondary analysis over all included datasets.
Cells 3 to 5 of pf04 (eyes and people, classifier and scores, comparisons and bootstrap) are copied unchanged from make_pf04.py,
and pf09b also uses pf04 cells 1 and 2 unchanged. Prints and saves aggregates only."""
import ast, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
PF04 = {n.targets[0].id: n.value.value for n in ast.parse((HERE / 'make_pf04.py').read_text()).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('C1', 'C2', 'C3', 'C4', 'C5')}

P1 = r'''# Cell 1 - settings and input files (constants as in pf04; 10 fold seeds fixed by amendment 1)
import glob, os, pathlib, re, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore', category=UserWarning)
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pf09_outputs'); OUT.mkdir(parents=True, exist_ok=True)
SEED, K, BOOT, MASK = 2027, 5, 2000, 10
C_GRID = (0.01, 0.1, 1, 10)
AGE_WINDOW = 5
SEEDS = (2027, 1, 2, 3, 4, 5, 6, 7, 8, 9)
N_JOBS = 4
S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
def find(pattern):
    hits = sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)); return hits[0] if hits else None
FILES = {k: find(k) for k in ('data.xlsx', 'regular-fundus-training.csv', 'regular-fundus-validation.csv', 'Challenge1_labels.xlsx', 'Challenge2_labels.xlsx',
         *[f'{d}_{m}_pf08{x}' for d in ('odir', 'deepdrid') for m in ('retfound', 'dinov2') for x in ('.npy', '_rows.csv')])}
missing = [k for k, v in FILES.items() if v is None]
print('missing inputs:', missing or 'none'); assert not missing
'''

P2 = r'''# Cell 2 - one row per photograph, with its feature row (ODIR-5K and DeepDRiD; rules as in pf06 and amendment 1)
num = lambda s: pd.to_numeric(s, errors='coerce')
DR_RX = re.compile(r'(non ?proliferative|proliferative)( diabetic)? retinopathy|diabetic retinopathy')
def dr_grade(kw):
    """pf06 rule: 0 none, 1 mild, 2 moderate, 3 severe nonproliferative, 4 proliferative, 9 retinopathy of unstated grade."""
    parts = [p.strip() for p in str(kw).lower().replace('，', ',').split(',')]
    g = 0
    for p in parts:
        if not DR_RX.search(p) or 'hypertensive' in p: continue
        if 'mild' in p: g = max(g, 1)
        elif 'moderate' in p: g = max(g, 2)
        elif 'severe nonproliferative' in p or 'severe non proliferative' in p: g = max(g, 3)
        elif 'proliferative' in p and 'non' not in p: g = max(g, 4)
        else: g = max(g, 9)
    return g
BAD_RX = re.compile(r'low image quality|no fundus image|optic dis[ck] photographically invisible')
OTHER_NORMAL = {}
def odir_images():
    t = pd.read_excel(FILES['data.xlsx']); rows = []
    for side, eye in (('Left', 'left'), ('Right', 'right')):
        kw = t[f'{side}-Diagnostic Keywords'].astype(str)
        rows.append(pd.DataFrame({'key': t[f'{side}-Fundus'].astype(str).map(lambda s: os.path.splitext(s)[0]), 'person': 'o' + t.ID.astype(str), 'eye': eye,
                                  'grade': kw.map(dr_grade).astype(float), 'adequate': ~kw.str.lower().str.contains(BAD_RX), 'camera': 'na',
                                  'age': num(t['Patient Age']), 'sex': (t['Patient Sex'].astype(str).str.lower() == 'female').astype(float),
                                  'diabetes': 1.0, 'normal': kw.str.lower().str.strip() == 'normal fundus'}))
    d = pd.concat(rows, ignore_index=True)
    # R1 flag: the person's eye without a retinopathy keyword is labelled "normal fundus" only
    g = d.groupby('person')
    OTHER_NORMAL.update({q: bool(((x.grade == 0) & x.normal).any()) for q, x in g})
    return d.drop(columns='normal')
def deepdrid_images():
    rows = []
    for split in ('training', 'validation'):
        t = pd.read_csv(FILES[f'regular-fundus-{split}.csv'])
        for _, r in t.iterrows():
            side = 'left' if '_l' in str(r.image_id) else 'right'
            rows.append((f'regular-fundus-{split}|{r.image_id}', f'{r.patient_id}{split[0]}', side,
                         r.left_eye_DR_Level if side == 'left' else r.right_eye_DR_Level, r['Overall quality']))
    ev, q2 = pd.read_excel(FILES['Challenge1_labels.xlsx']), pd.read_excel(FILES['Challenge2_labels.xlsx'])
    qual = dict(zip(q2.iloc[:, 0].astype(str), q2['Overall quality'])) if 'Overall quality' in q2 else {}
    for _, r in ev.iterrows():
        iid = str(r.iloc[0]); side = 'left' if '_l' in iid else 'right'
        rows.append((f'Online-Challenge1&2-Evaluation|{iid}', iid.split('_')[0] + 'e', side, r.iloc[1], qual.get(iid, np.nan)))
    d = pd.DataFrame(rows, columns=['key', 'person', 'eye', 'grade', 'quality'])
    d['grade'] = num(d.grade); d['acceptable'] = num(d.quality) == 1
    d['adequate'] = True   # primary: all graded photographs (amendment 1, 4.3)
    d['camera'] = 'na'; d['age'] = np.nan; d['sex'] = np.nan; d['diabetes'] = 1.0
    return d[d.grade.notna()].drop(columns='quality').reset_index(drop=True)
def features(name, model):
    rows = pd.read_csv(FILES[f'{name}_{model}_pf08_rows.csv']).file.astype(str)
    if name == 'odir': keys = rows.map(lambda s: os.path.splitext(s)[0])
    else: keys = rows.map(lambda s: s.split('/')[0] + '|' + os.path.splitext(os.path.basename(s))[0])
    X = np.load(FILES[f'{name}_{model}_pf08.npy'])
    assert len(keys) == len(X) and keys.is_unique, f'{name} {model}: keys and rows do not match'
    return dict(zip(keys, range(len(keys)))), X.astype(np.float32)
IMG = {'odir': odir_images(), 'deepdrid': deepdrid_images()}
for n, d in IMG.items(): print(f'{n}: graded photographs {len(d)}, adequate {int(d.adequate.sum())}, people {d.person.nunique()}')
'''

MS = r'''# Cell 6 - fold-seed averaging (amendment 1, 4.1): every quantity computed for each of the 10 seeds with the same resample of people, then averaged
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
def one_seed(d, feat, seed, adequate_only=True):
    with threadpool_limits(1):
        x, e, p = build(d, adequate_only)
        p = p[p.n_eyes >= 1]
        fold = assign_folds(p, seed)
        s, chosen = photo_scores(x, fold, feat)
        return dict(x=x, e=e, p=p, fold=fold, s=s, chosen=chosen, es=eye_scores(x, s, 'mean'))
def run_seeds(d, feat, adequate_only=True):
    if N_JOBS == 1: return [one_seed(d, feat, sd, adequate_only) for sd in SEEDS]
    return Parallel(n_jobs=N_JOBS)(delayed(one_seed)(d, feat, sd, adequate_only) for sd in SEEDS)
def seed_matrices(runs, similar=False):
    return [matrices(r['p'], r['e'], r['es'], r['fold'], similar) for r in runs]
def estimate_seeds(ms, focus=None, seed=SEED):
    """As pf04 estimate(), with the same bootstrap draws for every seed and the 10 values averaged."""
    n, nc = ms[0]['n'], ms[0]['nc']
    assert all(m['n'] == n and m['nc'] == nc for m in ms), 'people differ between seeds'
    r = np.random.default_rng(seed)
    Cp = r.multinomial(n, np.full(n, 1 / n), size=BOOT).astype(float)
    Cc = r.multinomial(nc, np.full(nc, 1 / nc), size=BOOT).astype(float)
    fs = [focus(m) if callable(focus) else focus for m in ms]
    pts = [concord(np.ones((1, n)), np.ones((1, nc)), m, f) for m, f in zip(ms, fs)]
    bts = [concord(Cp, Cc, m, f) for m, f in zip(ms, fs)]
    return ({q: float(np.mean([p[q][0] for p in pts])) for q in QUANT}, {q: np.mean([b[q] for b in bts], axis=0) for q in QUANT})
def ci(b): return np.nanpercentile(b, [2.5, 97.5])
def agreement(res, a, b):
    db = res[a][1]['main'] - res[b][1]['main']; dl, dh = ci(db)
    ia, ib = ci(res[a][1]['main']), ci(res[b][1]['main'])
    opposite = np.sign(res[a][0]['main']) != np.sign(res[b][0]['main']) and ((ia[0] > 0 or ia[1] < 0) or (ib[0] > 0 or ib[1] < 0))
    disagree = bool(opposite or dl > 0 or dh < 0)
    print(f"{a} minus {b} (main): {res[a][0]['main'] - res[b][0]['main']:.3f} ({dl:.3f} to {dh:.3f}) | datasets disagree: {disagree}")
    return disagree
def penalties(runs): return pd.Series([c for r in runs for c in r['chosen']]).value_counts().sort_index().to_dict()
'''

P7 = r'''# Cell 7 - primary analysis and second named result (new datasets alone, RETFound)
NEW = ('odir', 'deepdrid')
# label-only check before any score: person counts must equal the counts posted in amendment 1 (pf06)
EXPECTED = {'odir': (437, 2366), 'deepdrid': (131, 161), 'deepdrid acceptable': (33, 36)}
def counts(d): p = build(d)[2]; return int((p.type == 'clear').sum()), int((p.type == 'control').sum())
_acc = IMG['deepdrid'].copy(); _acc['adequate'] = _acc.acceptable
GOT = {'odir': counts(IMG['odir']), 'deepdrid': counts(IMG['deepdrid']), 'deepdrid acceptable': counts(_acc)}
print('clear pairs and control people from labels:', GOT, '| amendment 1:', EXPECTED); assert GOT == EXPECTED, 'loader does not reproduce the posted counts'
FEAT = {(n, m): features(n, m) for n in NEW for m in ('retfound', 'dinov2')}
t0 = time.time(); RUNS = {}
for n in NEW:
    RUNS[(n, 'retfound')] = run_seeds(IMG[n], FEAT[(n, 'retfound')])
    print(f'{n} RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min | penalty chosen (folds x seeds): {penalties(RUNS[(n, "retfound")])}')
MAT = {n: seed_matrices(RUNS[(n, 'retfound')]) for n in NEW}
RES = {n: estimate_seeds(MAT[n]) for n in NEW}
W = {n: MAT[n][0]['n'] for n in NEW}
for n in NEW:
    print(f"{n}: clear pairs {S(W[n])}, control people {S(MAT[n][0]['nc'])}")
    report('replication primary (10 seeds)', n, *RES[n], W[n], MAT[n][0]['nc'])
CPT, CBT = combine(RES, W)
report('replication primary (10 seeds)', 'combined new', CPT, CBT, sum(W.values()), sum(MAT[n][0]['nc'] for n in NEW))
lo, hi = ci(CBT['main'])
print(f"\nMAIN RESULT (C3 minus C1, ODIR-5K and DeepDRiD combined): {CPT['main']:.3f} (95% CI {lo:.3f} to {hi:.3f}): {verdict(lo, hi)}")
l2, h2 = ci(CBT['C3-C2'])
print(f"SECOND NAMED RESULT (C3 minus C2, combined): {CPT['C3-C2']:.3f} (95% CI {l2:.3f} to {h2:.3f}): {verdict(l2, h2)}")
for q in ('C2-C1', 'C1', 'C2', 'C3'):
    l3, h3 = ci(CBT[q]); print(f'  {q}: {CPT[q]:.3f} ({l3:.3f} to {h3:.3f})')
for n in NEW:
    for q in ('main', 'C3-C2'):
        l4, h4 = ci(RES[n][1][q]); print(f'  {n} {q}: {RES[n][0][q]:.3f} ({l4:.3f} to {h4:.3f}): {verdict(l4, h4)}')
DISAGREE = agreement(RES, 'odir', 'deepdrid')
np.savez(OUT / 'pf09_primary_bootstrap.npz', **{f'{n}__{q}__{k}': (RES[n][0][q] if k == 'pt' else RES[n][1][q]) for n in NEW for q in QUANT for k in ('pt', 'bt')},
         **{f'{n}__weight': W[n] for n in NEW}, **{f'{n}__controls': MAT[n][0]['nc'] for n in NEW})
print(f'primary analysis done: {(time.time() - t0) / 60:.1f} min')
'''

P8 = r'''# Cell 8 - sensitivity analyses R1 to R5 (amendment 1, 4.4)
# R1: ODIR-5K, clear pairs whose unaffected eye is "normal fundus" only (focus, as the pf04 subgroup analyses)
def r1_focus(m_people): return np.array([OTHER_NORMAL[q] for q in m_people])
cp_odir = RUNS[('odir', 'retfound')][0]['p']; cp_odir = cp_odir[cp_odir.type == 'clear'].index
f1 = r1_focus(cp_odir); r1 = estimate_seeds(MAT['odir'], focus=f1)
report('R1 ODIR-5K other eye "normal fundus" only', 'odir', *r1, int(f1.sum()), MAT['odir'][0]['nc'])
# R2: DeepDRiD, acceptable photographs only (models refit on them)
d2 = IMG['deepdrid'].copy(); d2['adequate'] = d2.acceptable
runs2 = run_seeds(d2, FEAT[('deepdrid', 'retfound')]); m2 = seed_matrices(runs2); r2 = estimate_seeds(m2)
report('R2 DeepDRiD acceptable quality only', 'deepdrid', *r2, m2[0]['n'], m2[0]['nc'])
# R3: DINOv2 features
res3, w3 = {}, {}
for n in NEW:
    RUNS[(n, 'dinov2')] = run_seeds(IMG[n], FEAT[(n, 'dinov2')]); m3 = seed_matrices(RUNS[(n, 'dinov2')])
    res3[n] = estimate_seeds(m3); w3[n] = m3[0]['n']; report('R3 DINOv2', n, *res3[n], w3[n], m3[0]['nc'])
report('R3 DINOv2', 'combined new', *combine(res3, w3), sum(w3.values()), sum(MAT[n][0]['nc'] for n in NEW))
# R4: similar control people (same fold, age within 5 years); ODIR-5K only (DeepDRiD records no age)
m4 = seed_matrices(RUNS[('odir', 'retfound')], similar=True)
r4 = estimate_seeds(m4, focus=lambda m: m['has3'])
w4 = int(round(np.mean([m['has3'].sum() for m in m4])))
report('R4 similar control people (age within 5 years)', 'odir', *r4, w4, m4[0]['nc'])
print(f'R4 odir: clear pairs left out (no age or no similar control in fold), mean over seeds: {S(m4[0]["n"] - w4)}')
# R5: unweighted mean of the new datasets
report('R5 unweighted mean', 'combined new', *combine(RES, {n: 1 for n in NEW}), sum(W.values()), sum(MAT[n][0]['nc'] for n in NEW))
'''

P9 = r'''# Cell 9 - save aggregates
T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf09_results.csv', index=False)
with pd.option_context('display.max_rows', 500, 'display.width', 200):
    print(T[T.quantity.isin(['main', 'C3-C2', 'C2-C1'])].to_string(index=False))
print('\nAggregates only. Groups of 1 to 9 are shown as <10.')
'''

B6 = r'''# Cell 7 - BRSET and mBRSET rerun with the 10 fold seeds of amendment 1 (RETFound), for the pooled secondary analysis
SEEDS = (2027, 1, 2, 3, 4, 5, 6, 7, 8, 9); N_JOBS = 4
OUT = pathlib.Path('/kaggle/working/pf09b_outputs'); OUT.mkdir(parents=True, exist_ok=True)
OLD = ('brset', 'mbrset')
FEAT = {(n, 'retfound'): features(n, 'retfound') for n in OLD}
t0 = time.time(); RUNS = {}
for n in OLD:
    RUNS[n] = run_seeds(IMG[n], FEAT[(n, 'retfound')])
    print(f'{n} RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min | penalty chosen (folds x seeds): {penalties(RUNS[n])}')
MAT = {n: seed_matrices(RUNS[n]) for n in OLD}
RES = {n: estimate_seeds(MAT[n]) for n in OLD}
W = {n: MAT[n][0]['n'] for n in OLD}
for n in OLD: report('BRSET and mBRSET, 10 seeds', n, *RES[n], W[n], MAT[n][0]['nc'])
report('BRSET and mBRSET, 10 seeds', 'combined first study', *combine(RES, W), sum(W.values()), sum(MAT[n][0]['nc'] for n in OLD))
np.savez(OUT / 'pf09b_bootstrap.npz', **{f'{n}__{q}__{k}': (RES[n][0][q] if k == 'pt' else RES[n][1][q]) for n in OLD for q in QUANT for k in ('pt', 'bt')},
         **{f'{n}__weight': W[n] for n in OLD}, **{f'{n}__controls': MAT[n][0]['nc'] for n in OLD})
T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf09b_results.csv', index=False)
with pd.option_context('display.max_rows', 200, 'display.width', 200): print(T.to_string(index=False))
print(f'done: {(time.time() - t0) / 60:.1f} min. Aggregates only. Groups of 1 to 9 are shown as <10.')
'''

C_POOL = r'''# pf09c - pooled secondary analysis (amendment 1, 4.2): all included datasets, weighted by clear pairs. Reads only the saved bootstrap aggregates.
import glob, numpy as np, pandas as pd
INP = '/kaggle/input'; OUT = '/kaggle/working/pf09c_pooled.csv'; MASK = 10; S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
QUANT = ('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3')
Z = {}
for f in sorted(glob.glob(INP + '/**/pf09_primary_bootstrap.npz', recursive=True) + glob.glob(INP + '/**/pf09b_bootstrap.npz', recursive=True)):
    Z.update(dict(np.load(f)))
names = sorted({k.split('__')[0] for k in Z}); print('datasets:', names); assert len(names) >= 4
W = {n: float(Z[f'{n}__weight']) for n in names}; TW = sum(W.values())
rows = []
for q in QUANT:
    pt = sum(W[n] * float(Z[f'{n}__{q}__pt']) for n in names) / TW
    bt = sum(W[n] * Z[f'{n}__{q}__bt'] for n in names) / TW
    lo, hi = np.nanpercentile(bt, [2.5, 97.5])
    rows.append({'analysis': 'pooled secondary (10 seeds)', 'dataset': '+'.join(names), 'quantity': q, 'estimate': round(pt, 4), 'ci_low': round(float(lo), 4),
                 'ci_high': round(float(hi), 4), 'clear_pairs': S(TW), 'control_people': S(sum(float(Z[f'{n}__controls']) for n in names))})
T = pd.DataFrame(rows); T.to_csv(OUT, index=False); print(T.to_string(index=False))
'''

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
def write(fname, title, cells):
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [title]}] + [cell(c) for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
    (HERE / fname).write_text(json.dumps(nb, indent=1))
if __name__ == '__main__':
    write('pf09_replication_analysis_cpu.ipynb', '# pf09: Paper 4 replication (amendment 1)\nODIR-5K and DeepDRiD. CPU, no internet. Aggregates only. Keep private.',
          [P1, P2, PF04['C3'], PF04['C4'], PF04['C5'], MS, P7, P8, P9])
    write('pf09b_brset_mbrset_10seeds_cpu.ipynb', '# pf09b: BRSET and mBRSET with 10 fold seeds (amendment 1, pooled secondary)\nCPU, no internet. Aggregates only. Keep private.',
          [PF04['C1'], PF04['C2'], PF04['C3'], PF04['C4'], PF04['C5'], MS.replace('# Cell 6', '# Cell 6 (pf09)'), B6])
    write('pf09c_pooled_cpu.ipynb', '# pf09c: pooled secondary analysis (amendment 1)\nReads saved aggregates only.', [C_POOL])
    print('written')
