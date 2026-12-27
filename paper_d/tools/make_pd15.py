"""Builds notebooks/pd15_r5_analysis_cpu.ipynb: agreement of AutoMorph with the manual tracing at three sizes (protocol Section 9)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Inputs
import os, sys, pathlib
import numpy as np, pandas as pd
def find(name): return next(pathlib.Path(r) for r, _, f in os.walk('/kaggle/input') if name in f)
P14 = find('features.csv'); META = find('metadata.xlsx'); OUT = pathlib.Path('/kaggle/working/pd15_outputs'); OUT.mkdir(exist_ok=True)
F, D, Q = (pd.read_csv(P14/f) for f in ('features.csv', 'dice.csv', 'quality.csv')); M = pd.read_excel(META/'metadata.xlsx')
M.index = M['image name'].astype(str).str.replace(r'\.\w+$', '', regex=True); CONDS = ['orig', 's880', 's521']; ids = sorted(F.image.unique()); n = len(ids)
KEYS = {'arteriolar_width': (45, 164), 'venular_width': None, 'vessel_density': None, 'fractal_dimension': None}; KEYS = list(KEYS)
G = {k: F.pivot(index='image', columns='cond', values=k).loc[ids] for k in KEYS}; DI = {k: D.pivot(index='image', columns='cond', values=k).loc[ids, CONDS] for k in ('dice_artery', 'dice_vein', 'dice_vessel')}
crop = F.pivot(index='image', columns='cond', values='crop').loc[ids]; assert set(ids) == set(M.index) and not any(g.isna().any().any() for g in G.values()), 'names or values missing'
SIZE = np.where(crop['orig'] > 1600, '2656x1992', '1280x1280'); QUAL = M.loc[ids, 'image quality'].values; DIS = M.loc[ids, 'disease type'].values
Q['image'], Q['cond'] = [Q.Name.map(lambda x: os.path.basename(x).rsplit('.', 1)[0].split('__')[i]) for i in (0, 1)]
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| images', n, '|', pd.Series(SIZE).value_counts().to_dict(), pd.Series(QUAL).value_counts().to_dict())
'''
C2 = r'''# Statistics: image bootstrap, the same resamples everywhere
B = 2000; rng = np.random.default_rng(11); IDX = rng.integers(0, n, (B, n)); ALL = np.arange(n)[None]
def boot(sel):
    if sel is None: return IDX
    p = np.flatnonzero(sel); return p[np.random.default_rng(11).integers(0, len(p), (B, len(p)))]
def mean_(d, I): return d[I].mean(1)
def limits(d, I): m, s = d[I].mean(1), d[I].std(1, ddof=1); return m - 1.96*s, m + 1.96*s
def icc(a, b, I):
    """ICC(2,1), two-way random effects, absolute agreement"""
    x, y = a[I], b[I]; k = x.shape[1]; g = (x.mean(1) + y.mean(1))/2; s = (x + y)/2; msr = 2*((s - g[:, None])**2).sum(1)/(k - 1); msc = k*((x.mean(1) - g)**2 + (y.mean(1) - g)**2)
    e = x - y; mse = ((e - e.mean(1)[:, None])**2).sum(1)/2/(k - 1); return (msr - mse)/(msr + mse + 2*(msc - mse)/k)
def slope(a, b, I): x, d = ((a + b)/2)[I], (a - b)[I]; x = x - x.mean(1)[:, None]; return (x*d).sum(1)/(x*x).sum(1)
ci = lambda v: np.percentile(v, [2.5, 97.5])
def row(f, args, sel=None):
    one = ALL if sel is None else np.flatnonzero(sel)[None]; r = f(*args, one); b = f(*args, boot(sel)); return (float(r[0]), *map(float, ci(b)))
f3 = lambda t, d=4: f'{t[0]:.{d}g} [{t[1]:.{d}g}, {t[2]:.{d}g}]'
'''
C3 = r'''# Agreement with the manual tracing at each size
def agreement(sel=None, conds=CONDS, label='all'):
    rows = []
    for k in KEYS:
        m = G[k]['manual'].values
        for c in conds:
            a = G[k][c].values; d = a - m; w = np.ones(n, bool) if sel is None else sel; one = ALL if sel is None else np.flatnonzero(sel)[None]; ref = m[w].mean(); lo, hi = limits(d, one), limits(d, boot(sel))
            r = {'set': label, 'biomarker': k, 'size': c, 'images': int(w.sum()), 'manual mean': ref, 'AutoMorph mean': a[w].mean()}
            for name, v in (('icc', row(icc, (a, m), sel)), ('difference', row(mean_, (d,), sel)), ('slope', row(slope, (a, m), sel))): r[name], r[name + '_lo'], r[name + '_hi'] = v
            ratio = lambda I: 100*(a[I].mean(1)/m[I].mean(1) - 1); r['difference_pct'], (r['pct_lo'], r['pct_hi']) = float(ratio(one)[0]), ci(ratio(boot(sel)))
            r['loa_lo'], r['loa_hi'] = float(lo[0][0]), float(lo[1][0]); (r['loa_lo_lo'], r['loa_lo_hi']), (r['loa_hi_lo'], r['loa_hi_hi']) = ci(hi[0]), ci(hi[1]); rows.append(r)
    return pd.DataFrame(rows)
def show(T):
    t3 = lambda r, a, b, c: f3((r[a], r[b], r[c])); return pd.DataFrame([{'biomarker': r['biomarker'], 'size': r['size'], 'n': r['images'], 'manual': f"{r['manual mean']:.4g}", 'AutoMorph': f"{r['AutoMorph mean']:.4g}", 'ICC(2,1)': t3(r, 'icc', 'icc_lo', 'icc_hi'), 'mean difference': t3(r, 'difference', 'difference_lo', 'difference_hi'), '% of manual': t3(r, 'difference_pct', 'pct_lo', 'pct_hi'),
        'lower limit': t3(r, 'loa_lo', 'loa_lo_lo', 'loa_lo_hi'), 'upper limit': t3(r, 'loa_hi', 'loa_hi_lo', 'loa_hi_hi'), 'slope on mean': t3(r, 'slope', 'slope_lo', 'slope_hi')} for _, r in T.iterrows()]).to_string(index=False)
A = agreement(); print('AutoMorph minus manual tracing (widths in grid units, 95% CI):'); print(show(A)); A.to_csv(OUT/'r5_agreement.csv', index=False)
rows = []
for k in KEYS:
    m = G[k]['manual'].values; o = G[k]['orig'].values
    for c in CONDS[1:]:
        a = G[k][c].values; ch = row(mean_, (a - o,)); pct = lambda I: 100*(a[I].mean(1) - o[I].mean(1))/m[I].mean(1); ab = lambda I: np.abs(a - m)[I].mean(1) - np.abs(o - m)[I].mean(1); di = lambda I: icc(a, m, I) - icc(o, m, I)
        rows.append({'biomarker': k, 'size': c, 'change in mean difference': f3(ch), 'in % of the manual mean': f3((pct(ALL)[0], *ci(pct(IDX)))), 'change in mean absolute difference': f3((ab(ALL)[0], *ci(ab(IDX)))), 'change in ICC': f3((di(ALL)[0], *ci(di(IDX)))), 'ICC with own original': f3(row(icc, (a, o)))})
C = pd.DataFrame(rows); print('\nReduced copy against the original size:'); print(C.to_string(index=False)); C.to_csv(OUT/'r5_change.csv', index=False)
rows = []
for k, t in DI.items():
    for c in CONDS: rows.append({'mask': k[5:], 'size': c, 'Dice': f3(row(mean_, (t[c].values,))), 'SD': round(t[c].std(), 4), 'minimum': round(t[c].min(), 4), 'change from original': '' if c == 'orig' else f3(row(mean_, ((t[c] - t['orig']).values,)))})
S = pd.DataFrame(rows); print('\nDice with the manual tracing:'); print(S.to_string(index=False)); S.to_csv(OUT/'r5_dice.csv', index=False)
'''
C4 = r'''# Descriptive: by image size and by quality label; quality grade of AutoMorph
parts = []
for name, v in (('image size', SIZE), ('quality label', QUAL)):
    for g in sorted(set(v)):
        t = agreement(v == g, label=g); parts.append(t); print(f'\n{name}: {g}, images {int((v == g).sum())}, median crop {crop.loc[v == g, "orig"].median():.0f} px'); print(show(t)); print('Dice:', {f'{k[5:]} {c}': round(float(DI[k].loc[v == g, c].mean()), 4) for k in DI for c in CONDS})
pd.concat(parts).to_csv(OUT/'r5_subgroups.csv', index=False)
print('\nimage size by quality label:'); print(pd.crosstab(SIZE, QUAL).to_string()); print('\nimage size by disease:'); print(pd.crosstab(SIZE, DIS).to_string()); print('\nAutoMorph quality grade (2 = reject) by size:'); print(pd.crosstab(Q.cond, Q.Prediction).to_string())
P = pd.concat({k: G[k] for k in KEYS}, axis=1); P.columns = [f'{a}__{b}' for a, b in P.columns]; P.assign(size=SIZE, quality=QUAL, disease=DIS).to_csv(OUT/'pd15_r5_per_image.csv'); print('\nwritten', sorted(p.name for p in OUT.iterdir()))
'''
C1 = C1.replace("KEYS = {'arteriolar_width': (45, 164), 'venular_width': None, 'vessel_density': None, 'fractal_dimension': None}; KEYS = list(KEYS)", "KEYS = ['arteriolar_width', 'venular_width', 'vessel_density', 'fractal_dimension']")
if __name__ == '__main__':
    code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
    md = ['# pd15: R5 analysis, agreement with manual tracing (CPU)\n', 'Inputs: the outputs of pd14-r5-seg-gpu and pd13-avseg-fetch-cpu.']
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md}] + [code(c) for c in (C1, C2, C3, C4)], 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT/'notebooks'/'pd15_r5_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
