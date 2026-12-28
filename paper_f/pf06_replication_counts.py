# pf06: replication counts from labels only (ODIR-5K, DeepDRiD; Messidor-2 grades). No image opened, no feature value read, no model.
# Kaggle: internet ON only to read DeepDRiD label files from its GitHub repository (CC BY-SA 4.0). No BRSET or mBRSET attached.
import glob, io, os, re, urllib.request, numpy as np, pandas as pd
INP = os.environ.get('PF06_INPUT', '/kaggle/input'); MASK = 10
S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
ROWS = []
def add(ds, item, n): ROWS.append((ds, item, n if isinstance(n, str) else S(n)))

# ---------- ODIR-5K: per-eye diagnostic keywords ----------
DR_RX = re.compile(r'(non ?proliferative|proliferative)( diabetic)? retinopathy|diabetic retinopathy')
def dr_grade(kw):
    """Grade from one eye's keywords: 0 none, 1 mild, 2 moderate, 3 severe nonproliferative, 4 proliferative, 9 DR of unstated grade."""
    k = str(kw).lower().replace('，', ',')
    parts = [p.strip() for p in k.split(',')]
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
def odir_tables():
    xl = sorted(glob.glob(INP + '/**/data.xlsx', recursive=True))
    if not xl: return None
    t = pd.read_excel(xl[0])
    return t
def odir_counts(t):
    lk, rk = t['Left-Diagnostic Keywords'].astype(str), t['Right-Diagnostic Keywords'].astype(str)
    gl, gr = lk.map(dr_grade), rk.map(dr_grade)
    okl, okr = ~lk.str.lower().str.contains(BAD_RX), ~rk.str.lower().str.contains(BAD_RX)
    norm = lambda k: k.str.lower().str.strip().isin(['normal fundus'])
    add('odir', 'patients in data.xlsx', len(t))
    add('odir', 'eyes with a DR keyword of unstated grade', int((gl == 9).sum() + (gr == 9).sum()))
    add('odir', 'eyes with a quality keyword (left out)', int((~okl).sum() + (~okr).sum()))
    both_ok = okl & okr
    one = both_ok & (((gl > 0) & (gr == 0)) | ((gr > 0) & (gl == 0)))
    add('odir', 'clear pairs (DR in one eye, no DR keyword in the other, both adequate)', int(one.sum()))
    other_norm = one & (((gl > 0) & norm(rk)) | ((gr > 0) & norm(lk)))
    add('odir', 'clear pairs whose other eye is "normal fundus" only', int(other_norm.sum()))
    worse = np.where(gl > 0, gl, gr)[one.values]
    for g, lab in ((1, 'mild'), (2, 'moderate'), (3, 'severe nonproliferative'), (4, 'proliferative'), (9, 'unstated grade')):
        add('odir', f'clear pairs, worse eye {lab}', int((worse == g).sum()))
    add('odir', 'retinopathy in both eyes (both adequate)', int((both_ok & (gl > 0) & (gr > 0)).sum()))
    ctrl = both_ok & (gl == 0) & (gr == 0)
    add('odir', 'controls: no DR keyword in either eye, both adequate', int(ctrl.sum()))
    add('odir', 'controls with both eyes "normal fundus" only', int((ctrl & norm(lk) & norm(rk)).sum()))
    add('odir', 'controls with D label (diabetes) = 1', int((ctrl & (t['D'] == 1)).sum()) if 'D' in t else 'no D column')
    return one, ctrl

# ---------- DeepDRiD: per image, two images per eye ----------
BASE = 'https://raw.githubusercontent.com/deepdrdoc/DeepDRiD/master/regular_fundus_images/'
def get(path):
    with urllib.request.urlopen(BASE + urllib.request.quote(path)) as r: return r.read()
def deepdrid_tables():
    tr = pd.read_csv(io.BytesIO(get('regular-fundus-training/regular-fundus-training.csv')))
    va = pd.read_csv(io.BytesIO(get('regular-fundus-validation/regular-fundus-validation.csv')))
    ev = pd.read_excel(io.BytesIO(get('Online-Challenge1&2-Evaluation/Challenge1_labels.xlsx')))
    q2 = pd.read_excel(io.BytesIO(get('Online-Challenge1&2-Evaluation/Challenge2_labels.xlsx')))
    src = pd.concat([pd.read_csv(io.BytesIO(get(f'regular-fundus-{s}/regular-fundus-source-{s}.csv'))) for s in ('training', 'validation')])
    return tr, va, ev, q2, src
def deepdrid_counts(tr, va, ev, q2, src):
    print('evaluation label columns:', list(ev.columns), '| quality columns:', list(q2.columns))
    rows = []
    for name, d in (('training', tr), ('validation', va)):
        for _, r in d.iterrows():
            side = 'l' if '_l' in str(r.image_id) else 'r'
            g = r.left_eye_DR_Level if side == 'l' else r.right_eye_DR_Level
            rows.append((str(r.patient_id) + name[0], name, side, g, r['Overall quality']))
    for _, r in ev.iterrows():
        iid = str(r.iloc[0]); side = 'l' if '_l' in iid else 'r'
        q = q2.loc[q2.iloc[:, 0].astype(str) == iid]
        qual = q['Overall quality'].iloc[0] if len(q) and 'Overall quality' in q else np.nan
        rows.append((iid.split('_')[0] + 'e', 'evaluation', side, r.iloc[1], qual))
    x = pd.DataFrame(rows, columns=['person', 'split', 'eye', 'grade', 'quality'])
    x['grade'] = pd.to_numeric(x.grade, errors='coerce'); x['quality'] = pd.to_numeric(x.quality, errors='coerce')
    add('deepdrid', 'images', len(x)); add('deepdrid', 'people', x.person.nunique())
    add('deepdrid', 'images with quality 1 (acceptable)', int((x.quality == 1).sum()))
    add('deepdrid', 'images with missing quality', int(x.quality.isna().sum()))
    a = x[(x.quality == 1) & x.grade.notna()]
    e = a.groupby(['person', 'eye']).agg(hi=('grade', 'max'), lo=('grade', 'min')).reset_index()
    e['split'] = (e.hi > 0) & (e.lo == 0)
    p = e.groupby('person').agg(hi=('hi', 'max'), lo=('hi', 'min'), split=('split', 'any'), n=('eye', 'nunique'))
    two = p.n == 2
    clear = two & (p.hi > 0) & (p.lo == 0) & ~p.split
    add('deepdrid', 'clear pairs (adequate images; images of one eye agree)', int(clear.sum()))
    add('deepdrid', 'DR in one eye, images of one eye disagree', int((two & (p.hi > 0) & (p.lo == 0) & p.split).sum()))
    for g, lab in ((1, 'mild'), (2, 'moderate'), (3, 'severe'), (4, 'proliferative')):
        add('deepdrid', f'clear pairs, worse eye {lab}', int((clear & (p.hi == g)).sum()))
    add('deepdrid', 'retinopathy in both eyes', int((two & (p.lo > 0)).sum()))
    add('deepdrid', 'controls: no DR in either eye', int((two & (p.hi == 0)).sum()))
    add('deepdrid', 'people with fewer than two adequate eyes', int((~two).sum()))
    s = src.groupby('Source').patient_id.nunique() if 'Source' in src else None
    if s is not None:
        for k, v in s.items(): add('deepdrid', f'people by source (training and validation): {k}', int(v))

# ---------- Messidor-2: grades only (pairing needs the ADCIS spreadsheet) ----------
def messidor_counts():
    f = sorted(glob.glob(INP + '/**/messidor_data.csv', recursive=True))
    if not f: add('messidor2', 'grades file', 'not attached'); return
    m = pd.read_csv(f[0]); print('messidor columns:', list(m.columns))
    add('messidor2', 'images with grades', len(m))
    g = m.get('adjudicated_gradable')
    if g is not None: add('messidor2', 'gradable images', int((g == 1).sum()))
    add('messidor2', 'eye pairing', 'not in the grades file; needs the ADCIS image-pairing spreadsheet')

# ---------- Existing ODIR feature files: row counts and index only ----------
def odir_feature_check():
    for m in ('retfound', 'dinov2'):
        f = sorted(glob.glob(f'{INP}/**/odir_{m}_official.npy', recursive=True))
        if not f: add('odir', f'{m} feature file', 'not found'); continue
        X = np.load(f[0], mmap_mode='r'); add('odir', f'{m} feature rows x columns', f'{X.shape[0]} x {X.shape[1]}')
    idx = sorted(glob.glob(INP + '/**/odir5k_index.csv', recursive=True))
    if idx:
        try: d = pd.read_csv(idx[0])
        except pd.errors.EmptyDataError: add('odir', 'odir5k_index.csv', 'empty file'); return
        print('odir index columns:', list(d.columns), '| rows', len(d))
        pc = [c for c in d.columns if 'path' in c.lower() or 'file' in c.lower()]
        if pc: print('path roots:', d[pc[0]].astype(str).str.extract(r'^(/kaggle/input/[^/]+/[^/]+)')[0].value_counts().head(5).to_dict())

t = odir_tables()
if t is not None: odir_counts(t)
else: add('odir', 'data.xlsx', 'not found')
odir_feature_check()
deepdrid_counts(*deepdrid_tables())
messidor_counts()
T = pd.DataFrame(ROWS, columns=['dataset', 'item', 'value'])
os.makedirs('pf06_outputs', exist_ok=True); T.to_csv('pf06_outputs/pf06_counts.csv', index=False)
with pd.option_context('display.max_rows', 200, 'display.width', 200, 'display.max_colwidth', 90): print(T.to_string(index=False))
print('\nAggregates only. Groups of 1 to 9 are shown as <10.')

# pf06 cell 2: DeepDRiD counts with all graded photographs (quality not restricted). Labels only.
tr, va, ev, q2, src = deepdrid_tables()
rows = []
for name, d in (('training', tr), ('validation', va)):
    for _, r in d.iterrows():
        side = 'l' if '_l' in str(r.image_id) else 'r'
        rows.append((str(r.patient_id) + name[0], side, r.left_eye_DR_Level if side == 'l' else r.right_eye_DR_Level))
for _, r in ev.iterrows():
    iid = str(r.iloc[0]); rows.append((iid.split('_')[0] + 'e', 'l' if '_l' in iid else 'r', r.iloc[1]))
x = pd.DataFrame(rows, columns=['person', 'eye', 'grade']); x['grade'] = pd.to_numeric(x.grade, errors='coerce'); x = x[x.grade.notna()]
e = x.groupby(['person', 'eye']).agg(hi=('grade', 'max'), lo=('grade', 'min')).reset_index(); e['split'] = (e.hi > 0) & (e.lo == 0)
p = e.groupby('person').agg(hi=('hi', 'max'), lo=('hi', 'min'), split=('split', 'any'), n=('eye', 'nunique')); two = p.n == 2
clear = two & (p.hi > 0) & (p.lo == 0) & ~p.split
R2 = [('people with two graded eyes', int(two.sum())), ('clear pairs', int(clear.sum())),
      ('clear pairs, worse eye mild', int((clear & (p.hi == 1)).sum())), ('clear pairs, worse eye moderate', int((clear & (p.hi == 2)).sum())),
      ('clear pairs, worse eye severe or proliferative', int((clear & (p.hi >= 3)).sum())),
      ('retinopathy in both eyes', int((two & (p.lo > 0)).sum())), ('controls: no DR in either eye', int((two & (p.hi == 0)).sum()))]
T2 = pd.DataFrame([('deepdrid, all graded photographs', k, S(v)) for k, v in R2], columns=['dataset', 'item', 'value'])
T2.to_csv('pf06_outputs/pf06_counts_deepdrid_all.csv', index=False)
print(T2.to_string(index=False))
