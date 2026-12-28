"""Builds pf04_which_eye_analysis_cpu.ipynb, the Paper 4 analysis as set out in the protocol.
Run only after the protocol is posted and after pf03. Prints and saves aggregates only."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
C1 = r'''# Cell 1 - settings and input files
import glob, os, pathlib, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings('ignore', category=UserWarning)
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pf04_outputs'); OUT.mkdir(parents=True, exist_ok=True)
SEED, K, BOOT, MASK = 2027, 5, 2000, 10
C_GRID = (0.01, 0.1, 1, 10)
S2_SEEDS = (1, 2, 3, 4, 5)
AGE_WINDOW = 5
S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
def find(pattern):
    hits = sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)); return hits[0] if hits else None
LABELS = {}
for p in sorted(glob.glob(INP + '/**/*.csv', recursive=True)):
    try: c = set(pd.read_csv(p, nrows=0).columns)
    except Exception: continue
    if 'brset' not in LABELS and {'image_id', 'patient_id', 'exam_eye', 'DR_ICDR'} <= c and 'split' not in c: LABELS['brset'] = p
    if 'mbrset' not in LABELS and {'patient', 'file', 'laterality', 'final_icdr'} <= c and 'split' not in c: LABELS['mbrset'] = p
FILES = {k: find(k) for k in ('brset_index.csv', 'mbrset_retfound_official_v2.npy', 'mbrset_retfound_official_v2_rows.csv', 'mbrset_dinov2_official.npy',
         *[f'brset_{s}_{m}_official.npy' for m in ('retfound', 'dinov2') for s in ('train', 'val', 'test')])}
missing = [k for k, v in FILES.items() if v is None] + [k for k in ('brset', 'mbrset') if k not in LABELS]
print('missing inputs:', missing or 'none'); assert not missing
'''
C2 = r'''# Cell 2 - one row per photograph, with its feature row
YES, NO = ('yes', '1', '1.0', 'true', 'sim'), ('no', '0', '0.0', 'false', 'nao', 'não')
def yn(s):
    s = s.astype(str).str.strip().str.lower()
    return pd.Series(np.where(s.isin(YES), 1.0, np.where(s.isin(NO), 0.0, np.nan)), index=s.index)
num = lambda s: pd.to_numeric(s, errors='coerce')
def binary(s):
    s = s.astype(str).str.strip().str.lower(); vals = sorted(v for v in s.unique() if v not in ('nan', ''))
    return pd.Series(np.where(s.isin(vals[:1]), 1.0, np.where(s.isin(vals[1:2]), 0.0, np.nan)), index=s.index), vals
def images(name):
    t = pd.read_csv(LABELS[name])
    if name == 'brset':
        d = pd.DataFrame({'key': t.image_id.astype(str), 'person': 'b' + t.patient_id.astype(str), 'eye': t.exam_eye.astype(str).str.strip(),
                          'grade': num(t.DR_ICDR), 'adequate': t.quality.astype(str).str.lower().str.startswith('adequate'),
                          'camera': np.where(t.camera.astype(str).str.upper().str.contains('NIKON'), 'Nikon', 'Canon'),
                          'age': num(t.patient_age), 'sex': binary(t.patient_sex)[0], 'diabetes': yn(t.diabetes)})
        print('brset sex codes (first coded 1):', binary(t.patient_sex)[1])
    else:
        d = pd.DataFrame({'key': t.file.astype(str).map(lambda s: os.path.splitext(s)[0]), 'person': 'm' + t.patient.astype(str),
                          'eye': t.laterality.astype(str).str.strip().str.lower(), 'grade': num(t.final_icdr),
                          'adequate': yn(t.final_quality) == 1, 'camera': 'handheld', 'age': num(t.age),
                          'sex': binary(t.sex)[0], 'diabetes': 1.0, 'dm_time': num(t.dm_time), 'insulin': yn(t.insulin)})
        print('mbrset sex codes (first coded 1):', binary(t.sex)[1], '| insulin recorded:', int(d.insulin.notna().sum()), 'of', len(d))
    return d[d.grade.notna() & ~d.eye.isin(['nan', ''])].reset_index(drop=True)
def features(name, model):
    if name == 'brset':
        bi = pd.read_csv(FILES['brset_index.csv'])
        keys = sum((bi[bi.split == s].image_id.astype(str).tolist() for s in ('train', 'val', 'test')), [])
        X = np.concatenate([np.load(FILES[f'brset_{s}_{model}_official.npy']) for s in ('train', 'val', 'test')])
    elif model == 'retfound':
        keys = pd.read_csv(FILES['mbrset_retfound_official_v2_rows.csv']).file.astype(str).tolist()
        X = np.load(FILES['mbrset_retfound_official_v2.npy'])
    else:
        t = pd.read_csv(LABELS['mbrset'])
        rel = pathlib.Path(LABELS['mbrset']).relative_to(INP).parts
        root = pathlib.Path(INP, *rel[:3]) if rel[0] in ('datasets', 'notebooks') else pathlib.Path(INP, rel[0])
        dirs = {}
        for ext in ('jpg', 'jpeg', 'png'):
            for f in glob.glob(f'{root}/**/*.{ext}', recursive=True): dirs[os.path.dirname(f)] = dirs.get(os.path.dirname(f), 0) + 1
        img_dir = max(dirs.items(), key=lambda kv: kv[1])[0]
        stems = [os.path.splitext(str(f))[0] for f in t.file]
        keys = [s for s in stems if any(os.path.exists(os.path.join(img_dir, s + e)) for e in ('.jpg', '.jpeg', '.png'))]
        X = np.load(FILES['mbrset_dinov2_official.npy'])
    assert len(keys) == len(X), f'{name} {model}: {len(keys)} keys for {len(X)} feature rows'
    return dict(zip(keys, range(len(keys)))), X.astype(np.float32)
IMG = {n: images(n) for n in ('brset', 'mbrset')}
for n, d in IMG.items(): print(f'{n}: graded photographs {len(d)}, adequate {int(d.adequate.sum())}, people {d.person.nunique()}')
for n, d in IMG.items():
    per = d.groupby('person').agg(photos=('key', 'size'), codes=('eye', 'nunique'))
    print(f'{n}: people with two or more graded photographs all under one eye code (left out): {S(int(((per.photos >= 2) & (per.codes == 1)).sum()))}')
'''
C3 = r'''# Cell 3 - eyes, people and person types
def build(d, adequate_only=True):
    x = d[d.adequate] if adequate_only else d
    e = x.groupby(['person', 'eye']).agg(grade=('grade', 'max'), low=('grade', 'min'), camera=('camera', 'first')).reset_index()
    e['split'] = (e.grade > 0) & (e.low == 0)
    n_eyes = e.groupby('person').eye.nunique()
    info = x.groupby('person').agg(age=('age', 'max'), sex=('sex', 'max'), diabetes=('diabetes', 'max'),
                                   **({'dm_time': ('dm_time', 'max'), 'insulin': ('insulin', 'max')} if 'dm_time' in x else {}))
    p = e.groupby('person').agg(hi=('grade', 'max'), lo=('grade', 'min'), split=('split', 'any')).join(info).join(n_eyes.rename('n_eyes'))
    two = p.n_eyes == 2
    p['type'] = 'other'
    p.loc[two & (p.hi > 0) & (p.lo == 0) & ~p.split, 'type'] = 'clear'
    p.loc[two & (p.lo > 0), 'type'] = 'both'
    p.loc[two & (p.hi == 0) & (p.diabetes == 1), 'type'] = 'control'
    return x.reset_index(drop=True), e, p
def assign_folds(p, seed):
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=seed)
    f = pd.Series(-1, index=p.index)
    for k, (_, te) in enumerate(skf.split(p.index.values, p['type'].values)): f.iloc[te] = k
    return f
'''
C4 = r'''# Cell 4 - cross-validated photograph scores from frozen features (logistic regression, L2)
def fit(X, y, groups):
    best, best_auc = C_GRID[0], -1
    for C in C_GRID:
        aucs = []
        for tr, va in GroupKFold(n_splits=K).split(X, y, groups):
            if len(set(y[va])) < 2: continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[va], m.decision_function(X[va])))
        if aucs and np.mean(aucs) > best_auc: best, best_auc = C, float(np.mean(aucs))
    return make_pipeline(StandardScaler(), LogisticRegression(C=best, max_iter=2000)).fit(X, y), best
def photo_scores(x, fold, feat):
    rows, X = feat
    idx = x.key.map(rows)
    assert idx.notna().all(), f'{int(idx.isna().sum())} photographs have no feature row'
    Xa, y = X[idx.astype(int).values], (x.grade.values > 0).astype(int)
    f = x.person.map(fold).values
    s, chosen = np.full(len(x), np.nan), []
    for k in range(K):
        tr, te = f != k, f == k
        m, C = fit(Xa[tr], y[tr], x.person.values[tr]); chosen.append(C)
        s[te] = m.decision_function(Xa[te])
    return s, chosen
def eye_scores(x, s, how='mean'):
    return pd.Series(s, index=x.index).groupby([x.person, x.eye]).agg(how)
'''
C5 = r'''# Cell 5 - the three comparisons and the bootstrap
def gt(a, b): return (a > b) + 0.5 * (a == b)
def matrices(p, e, es, fold, similar=False):
    """Same diseased eyes compared with (1) own unaffected eye, (2) unaffected eyes of other clear-pair people, (3) both eyes of control people. Same fold only."""
    cp = p[p.type == 'clear']; ct = p[p.type == 'control']
    ev = e.set_index(['person', 'eye'])
    dis, una, dcam = [], [], []
    for q in cp.index:
        g = ev.loc[q]
        de, ue = g.grade.idxmax(), g.grade.idxmin()
        dis.append(es[(q, de)]); una.append(es[(q, ue)]); dcam.append(g.loc[de, 'camera'])
    dis, una, dcam = np.array(dis), np.array(una), np.array(dcam)
    fp, fc = fold.loc[cp.index].values, fold.loc[ct.index].values
    ce = [ev.loc[q] for q in ct.index]
    c_sc = np.array([[es[(q, i)] for i in g.index] for q, g in zip(ct.index, ce)])
    c_cam = np.array([g.camera.tolist() for g in ce])
    w = gt(dis, una)
    S2 = (fp[:, None] == fp[None, :]) & ~np.eye(len(cp), dtype=bool)
    M2 = gt(dis[:, None], una[None, :]) * S2
    same = (fp[:, None] == fc[None, :])
    if similar:
        a_p, a_c = cp.age.values, ct.age.values
        near = (np.abs(a_p[:, None] - a_c[None, :]) <= AGE_WINDOW) & np.isfinite(a_p)[:, None] & np.isfinite(a_c)[None, :]
        okeye = (dcam[:, None, None] == c_cam[None, :, :]) & (same & near)[:, :, None]
    else:
        okeye = np.repeat(same[:, :, None], 2, axis=2)
    M3 = (gt(dis[:, None, None], c_sc[None, :, :]) * okeye).sum(2)
    S3 = okeye.sum(2).astype(float)
    return dict(w=w, M2=M2, S2=S2.astype(float), M3=M3, S3=S3, n=len(cp), nc=len(ct), worse=cp.hi.values, has3=S3.sum(1) > 0)
def concord(Cp, Cc, m, focus=None):
    focus = np.ones(m['n']) if focus is None else focus.astype(float)
    with np.errstate(invalid='ignore', divide='ignore'):
        b2 = (Cp @ m['M2'].T) / (Cp @ m['S2'].T)
        b3 = (Cc @ m['M3'].T) / (Cc @ m['S3'].T)
    out = {}
    for name, b in (('C1', np.broadcast_to(m['w'], Cp.shape)), ('C2', b2), ('C3', b3)):
        k = Cp * focus * np.isfinite(b)
        out[name] = (k * np.nan_to_num(b)).sum(1) / k.sum(1)
    out['main'] = out['C3'] - out['C1']; out['C3-C2'] = out['C3'] - out['C2']; out['C2-C1'] = out['C2'] - out['C1']
    return out
def estimate(m, focus=None, seed=SEED):
    pt = {k: v[0] for k, v in concord(np.ones((1, m['n'])), np.ones((1, m['nc'])), m, focus).items()}
    r = np.random.default_rng(seed)
    Cp = r.multinomial(m['n'], np.full(m['n'], 1 / m['n']), size=BOOT).astype(float)
    Cc = r.multinomial(m['nc'], np.full(m['nc'], 1 / m['nc']), size=BOOT).astype(float)
    return pt, concord(Cp, Cc, m, focus)
QUANT = ('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3')
def combine(res, weights):
    """res: {dataset: (point, boot)}; weights: {dataset: w}. Returns point and bootstrap of the weighted mean."""
    W = sum(weights.values())
    pt = {q: sum(weights[d] * res[d][0][q] for d in res) / W for q in QUANT}
    bt = {q: sum(weights[d] * res[d][1][q] for d in res) / W for q in QUANT}
    return pt, bt
ROWS = []
def report(analysis, dataset, pt, bt, n_pairs, n_controls):
    for q in QUANT:
        lo, hi = np.nanpercentile(bt[q], [2.5, 97.5])
        ROWS.append({'analysis': analysis, 'dataset': dataset, 'quantity': q, 'estimate': round(float(pt[q]), 4),
                     'ci_low': round(float(lo), 4), 'ci_high': round(float(hi), 4), 'clear_pairs': S(n_pairs), 'control_people': S(n_controls)})
def verdict(lo, hi):
    if lo > 0: return 'positive: the usual comparison overstates the ability to tell which eye is diseased'
    if hi < 0: return 'negative: the usual comparison understates the ability to tell which eye is diseased'
    return 'inconclusive (interval includes zero)'
'''
C6 = r'''# Cell 6 - one full run: folds, scores, three comparisons, per dataset and combined
def run(model='retfound', seed=SEED, adequate_only=True, how='mean', data=None):
    out = {}
    for name in ('brset', 'mbrset'):
        if data and name in data: out[name] = data[name]; continue
        x, e, p = build(IMG[name], adequate_only)
        p = p[p.n_eyes >= 1]
        fold = assign_folds(p, seed)
        s, chosen = photo_scores(x, fold, FEAT[(name, model)])
        out[name] = dict(x=x, e=e, p=p, fold=fold, s=s, chosen=chosen, es=eye_scores(x, s, how))
    return out
FEAT = {(n, m): features(n, m) for n in ('brset', 'mbrset') for m in ('retfound', 'dinov2')}
t0 = time.time()
PRIMARY = run()
print(f'primary run: {(time.time() - t0) / 60:.1f} min')
RES, MAT = {}, {}
for name, r in PRIMARY.items():
    MAT[name] = matrices(r['p'], r['e'], r['es'], r['fold'])
    RES[name] = estimate(MAT[name])
    print(f"{name}: clear pairs {S(MAT[name]['n'])}, control people {S(MAT[name]['nc'])}, penalty chosen per fold {r['chosen']}")
W = {d: MAT[d]['n'] for d in MAT}
for d in RES: report('primary', d, *RES[d], MAT[d]['n'], MAT[d]['nc'])
CPT, CBT = combine(RES, W)
report('primary', 'combined', CPT, CBT, sum(W.values()), sum(MAT[d]['nc'] for d in MAT))
lo, hi = np.nanpercentile(CBT['main'], [2.5, 97.5])
print(f"\nMAIN RESULT (C3 minus C1, combined): {CPT['main']:.3f} (95% CI {lo:.3f} to {hi:.3f}): {verdict(lo, hi)}")
for q in ('C3-C2', 'C2-C1'):
    l2, h2 = np.nanpercentile(CBT[q], [2.5, 97.5]); print(f'  {q}: {CPT[q]:.3f} ({l2:.3f} to {h2:.3f})')
db = RES['brset'][1]['main'] - RES['mbrset'][1]['main']; dl, dh = np.nanpercentile(db, [2.5, 97.5])
ib, imb = [np.nanpercentile(RES[d][1]['main'], [2.5, 97.5]) for d in ('brset', 'mbrset')]
opposite = np.sign(RES['brset'][0]['main']) != np.sign(RES['mbrset'][0]['main']) and ((ib[0] > 0 or ib[1] < 0) or (imb[0] > 0 or imb[1] < 0))
disagree = opposite or dl > 0 or dh < 0
print(f"BRSET minus mBRSET: {RES['brset'][0]['main'] - RES['mbrset'][0]['main']:.3f} ({dl:.3f} to {dh:.3f}) | datasets disagree: {disagree}")
'''
C7 = r'''# Cell 7 - secondary outcomes
def adjusted(name, r, seed=SEED):
    p, e, es, fold = r['p'], r['e'], r['es'], r['fold']
    ev = e.set_index(['person', 'eye'])
    rows = []
    for q in p.index[p.type.isin(['clear', 'control'])]:
        g = ev.loc[q]
        eyes = [g.grade.idxmin()] if p.loc[q, 'type'] == 'clear' else list(g.index)
        for i in eyes: rows.append((q, int(p.loc[q, 'type'] == 'clear'), es[(q, i)], p.loc[q, 'age'], p.loc[q, 'sex'], fold[q], g.loc[i, 'camera']))
    t = pd.DataFrame(rows, columns=['person', 'group', 'score', 'age', 'sex', 'fold', 'camera']).dropna()
    def design(t):
        X = pd.concat([t[['group', 'age', 'sex']], pd.get_dummies(t.fold, prefix='f', drop_first=True, dtype=float)] +
                      ([pd.get_dummies(t.camera, prefix='c', drop_first=True, dtype=float)] if name == 'brset' else []), axis=1)
        return np.column_stack([np.ones(len(t)), X.values.astype(float)])
    coef = lambda t: np.linalg.lstsq(design(t), t.score.values, rcond=None)[0][1]
    t = t.reset_index(drop=True); est = coef(t); rng = np.random.default_rng(seed)
    rows_of = {q: g.index.values for q, g in t.groupby('person')}
    grp = t.groupby('person').group.first()
    cl, co = grp.index[grp == 1].values, grp.index[grp == 0].values
    bt = []
    for _ in range(BOOT):
        pick = np.concatenate([rng.choice(cl, len(cl)), rng.choice(co, len(co))])
        bt.append(coef(t.iloc[np.concatenate([rows_of[q] for q in pick])]))
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return est, lo, hi, int((t.group == 1).sum()), int(t[t.group == 0].person.nunique())
SEC = []
for name in ('mbrset', 'brset'):
    est, lo, hi, n1, n0 = adjusted(name, PRIMARY[name])
    SEC.append({'analysis': 'unaffected eye vs control eyes, adjusted (logit score difference)', 'dataset': name, 'estimate': round(est, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4), 'n': f'{S(n1)} unaffected eyes, {S(n0)} control people'})
def fold_auc(r, score_of_eye):
    e = r['e'].copy(); e['score'] = [score_of_eye(q, i) for q, i in zip(e.person, e.eye)]; e['fold'] = e.person.map(r['fold'])
    e = e.dropna(subset=['score'])
    aucs = [roc_auc_score(g.grade > 0, g.score) for _, g in e.groupby('fold') if (g.grade > 0).nunique() == 2]
    return float(np.mean(aucs)), e
for name, r in PRIMARY.items():
    auc, e = fold_auc(r, lambda q, i: r['es'][(q, i)])
    e = e.reset_index(drop=True); rng = np.random.default_rng(SEED); bt = []
    rows_of = {q: g.index.values for q, g in e.groupby('person')}; people = np.array(list(rows_of))
    yv, sv, fv = (e.grade > 0).values, e.score.values, e.fold.values
    for _ in range(BOOT):
        ix = np.concatenate([rows_of[q] for q in rng.choice(people, len(people))])
        bt.append(np.mean([roc_auc_score(yv[ix][fv[ix] == k], sv[ix][fv[ix] == k]) for k in range(K) if len(set(yv[ix][fv[ix] == k])) == 2]))
    lo, hi = np.percentile(bt, [2.5, 97.5])
    SEC.append({'analysis': 'eye-level AUROC (mean over folds)', 'dataset': name, 'estimate': round(auc, 4), 'ci_low': round(lo, 4), 'ci_high': round(hi, 4), 'n': f'{S(len(e))} eyes'})
for label, mask in (('worse eye mild', lambda m: m['worse'] == 1), ('worse eye moderate or worse', lambda m: m['worse'] >= 2)):
    sub = {d: estimate(MAT[d], focus=mask(MAT[d])) for d in MAT}
    wsub = {d: int(mask(MAT[d]).sum()) for d in MAT}
    for d in sub: report(f'severity: {label}', d, *sub[d], wsub[d], MAT[d]['nc'])
    report(f'severity: {label}', 'combined', *combine(sub, wsub), sum(wsub.values()), sum(MAT[d]['nc'] for d in MAT))
for name, r in PRIMARY.items():
    cols = ['age', 'sex'] + (['dm_time', 'insulin'] if name == 'mbrset' else [])
    p = r['p'].dropna(subset=cols); e = r['e'][r['e'].person.isin(p.index)].copy()
    e['fold'] = e.person.map(r['fold']); e['y'] = (e.grade > 0).astype(int); score = {}
    for k in range(K):
        tr, te = e[e.fold != k], e[e.fold == k]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(p.loc[tr.person, cols].values, tr.y)
        for q in te.person.unique(): score[q] = m.decision_function(p.loc[[q], cols].values)[0]
    e['score'] = e.person.map(score)
    aucs = [roc_auc_score(g.y, g.score) for _, g in e.groupby('fold') if g.y.nunique() == 2]
    clear = [q for q in p.index[p.type == 'clear'] if q in score]
    c1 = float(np.mean([gt(score[q], score[q]) for q in clear])) if clear else float('nan')
    SEC.append({'analysis': 'person-only model: eye-level AUROC (C1 is 0.5 by construction)', 'dataset': name, 'estimate': round(float(np.mean(aucs)), 4), 'ci_low': np.nan, 'ci_high': np.nan, 'n': f'{S(len(e))} eyes, C1 = {c1:.1f}'})
print(pd.DataFrame(SEC).to_string(index=False))
'''
C8 = r'''# Cell 8 - sensitivity analyses
def full(analysis, out):
    res, mat = {}, {}
    for d, r in out.items():
        mat[d] = matrices(r['p'], r['e'], r['es'], r['fold']); res[d] = estimate(mat[d])
        report(analysis, d, *res[d], mat[d]['n'], mat[d]['nc'])
    w = {d: mat[d]['n'] for d in mat}
    pt, bt = combine(res, w); report(analysis, 'combined', pt, bt, sum(w.values()), sum(mat[d]['nc'] for d in mat))
    return pt, bt
t0 = time.time()
full('S1 BRSET all graded photographs', run(adequate_only=False, data={'mbrset': PRIMARY['mbrset']}))
spread = []
for sd in S2_SEEDS:
    pt, _ = full(f'S2 fold seed {sd}', run(seed=sd)); spread.append(pt['main'])
print(f'S2 combined main outcome over seeds {S2_SEEDS}: min {min(spread):.3f}, max {max(spread):.3f}, mean {np.mean(spread):.3f}')
full('S3 DINOv2 features', run(model='dinov2'))
mb = dict(PRIMARY['mbrset']); mb['es'] = eye_scores(mb['x'], mb['s'], 'max')
full('S4 mBRSET eye score as maximum', {'brset': PRIMARY['brset'], 'mbrset': mb})
report('S5 unweighted mean of datasets', 'combined', *combine(RES, {d: 1 for d in RES}), sum(W.values()), sum(MAT[d]['nc'] for d in MAT))
res6, w6 = {}, {}
for d, r in PRIMARY.items():
    m6 = matrices(r['p'], r['e'], r['es'], r['fold'], similar=True)
    res6[d] = estimate(m6, focus=m6['has3']); w6[d] = int(m6['has3'].sum())
    report('S6 similar control people (same camera, age within 5 years)', d, *res6[d], w6[d], m6['nc'])
    print(f'S6 {d}: clear pairs left out (no age or no similar control in fold): {S(m6["n"] - w6[d])}')
report('S6 similar control people (same camera, age within 5 years)', 'combined', *combine(res6, w6), sum(w6.values()), sum(MAT[d]['nc'] for d in MAT))
print(f'sensitivity analyses: {(time.time() - t0) / 60:.1f} min')
'''
C9 = r'''# Cell 9 - save aggregates
T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf04_results.csv', index=False)
pd.DataFrame(SEC).to_csv(OUT / 'pf04_secondary.csv', index=False)
with pd.option_context('display.max_rows', 500, 'display.width', 200):
    print(T[T.quantity.isin(['main', 'C3-C2', 'C2-C1'])].to_string(index=False))
print('\nAggregates only. Groups of 1 to 9 are shown as <10.')
'''
def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pf04: Paper 4 analysis\n', 'Implements the posted protocol. CPU, no internet. Prints and saves aggregates only. Keep this notebook private.']}] + [cell(c) for c in (C1, C2, C3, C4, C5, C6, C7, C8, C9)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
(HERE / 'pf04_which_eye_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
