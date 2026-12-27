"""Builds notebooks/pd10_r1_analysis_cpu.ipynb: analysis of experiment R1 (protocol Sections 5 and 12)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Inputs
import os, sys, json, pathlib
import numpy as np, pandas as pd
from PIL import Image
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pd10_outputs'); OUT.mkdir(parents=True, exist_ok=True)
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__)
WANT = {'pd01_outputs', 'pd02_outputs', 'm3_pd02_outputs_0', 'm3_pd02_outputs_1', 'pb02c_outputs'}; found = {k: [] for k in WANT}
for root, dirs, _ in os.walk(INP):
    for d in dirs:
        if d in WANT: found[d].append(os.path.join(root, d))
    dirs[:] = [d for d in dirs if d not in WANT and d != 'fundus_photos' and not d.startswith('chunk')]
print({k: len(v) for k, v in found.items()}); assert all(found.values()), 'an input is missing'
stem = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]; base_id = lambda n: stem(n).split('__')[0]; variant = lambda n: stem(n).split('__')[1] if '__' in stem(n) else 'orig'
FRZ = pathlib.Path(found['pd01_outputs'][0]); frz = json.load(open(FRZ/'freeze.json')); R1 = pd.read_csv(FRZ/'r1_sample.csv')
CONDS = ['c100', 's50', 's880', 's25', 's18']; LOWER = CONDS[1:]; SCALE = {'c100': 1.0, 's50': .5, 's880': frz['S880'], 's25': .25, 's18': frz['S18']}
PRIM = {'vessel_density': 'Vessel_density', 'fractal_dimension': 'Fractal_dimension', 'mean_width': 'Average_width', 'arteriolar_width': 'Artery_Average_width', 'venular_width': 'Vein_Average_width'}
WID = ['mean_width', 'arteriolar_width', 'venular_width']; M_REP = {k: frz['margins'][k]['m_rep'] for k in PRIM}
F = pd.concat([pd.read_csv(found[f'm3_pd02_outputs_{i}'][0] + '/ALL_Macular_Features.csv') for i in (0, 1)], ignore_index=True)
F['image_id'], F['cond'] = F.Name.map(base_id), F.Name.map(variant); assert not F.duplicated(['image_id', 'cond']).any()
D2 = found['pd02_outputs'][0]; chunks = sorted(c for c in os.listdir(D2) if os.path.isdir(os.path.join(D2, c)))
crop = pd.concat([pd.read_csv(os.path.join(D2, c, 'M0', 'crop_info.csv')) for c in chunks], ignore_index=True)
crop['image_id'], crop['cond'] = crop.Name.map(base_id), crop.Name.map(variant); crop['crop'] = 2*crop.radius
assert np.allclose(crop.Scale_resolution, 8*crop.crop/912), 'scale factor differs from the code reading'
key = pd.MultiIndex.from_product([R1.image_id, CONDS], names=['image_id', 'cond'])
crop = crop.set_index(['image_id', 'cond']).reindex(key); F = F.set_index(['image_id', 'cond']).reindex(key); assert crop.crop.notna().all()
AU = pd.DataFrame({k: pd.to_numeric(F[c], errors='coerce') for k, c in PRIM.items()}); GRID = AU.copy()
for k in WID: GRID[k] = AU[k]/crop.Scale_resolution
RAW = GRID.copy(); IN = pd.DataFrame({k: GRID[k].between(frz['margins'][k]['lo'], frz['margins'][k]['hi']) for k in PRIM}); GRID = GRID.where(IN)
print('images', len(R1), '| patients', R1.patient_id.nunique(), '| rows with features', int(F.Name.notna().sum()))
print('values outside the frozen bounds, by size:\n', (RAW.notna() & ~IN).groupby('cond').sum().loc[CONDS].to_string())
'''
C2 = r'''# Statistics: patient-clustered bootstrap, ICC(2,1), Bland-Altman for several images per patient
B = 2000; up, code = np.unique(R1.patient_id.values, return_inverse=True); rng = np.random.default_rng(11)
W = np.array([np.bincount(rng.integers(0, 1, 0), minlength=len(up)) + np.bincount(np.searchsorted(up, rng.choice(up, len(up))), minlength=len(up)) for _ in range(B)], float)
ONE = np.ones((1, len(up)))
def bysum(x, w, c): return w @ np.bincount(c, x, minlength=len(up))
def mean_b(d, c, w): return bysum(d, w, c)/bysum(np.ones(len(d)), w, c)
def icc_b(a, b, c, w):
    n = bysum(np.ones(len(a)), w, c); m = (a + b)/2; g = bysum(m, w, c)/n; ma, mb = bysum(a, w, c)/n, bysum(b, w, c)/n
    msr = 2*(bysum(m*m, w, c) - n*g*g)/(n - 1); msc = n*((ma - g)**2 + (mb - g)**2); d = a - b; sse = (bysum(d*d, w, c) - n*(ma - mb)**2)/2; mse = sse/(n - 1)
    return (msr - mse)/(msr + mse + 2*(msc - mse)/n)
def ba_b(d, c, w):
    m = np.bincount(c, minlength=len(up)).astype(float); s = np.bincount(c, d, minlength=len(up)); q = np.bincount(c, d*d, minlength=len(up))
    has = (m > 0).astype(float); mp = np.where(m > 0, m, 1); N, K = w @ m, w @ has; mu = (w @ s)/N
    msb = ((w @ (s*s/mp)) - N*mu*mu)/(K - 1); ssw = w @ (q - s*s/mp); msw = np.where(N > K, ssw/np.where(N > K, N - K, 1), 0)
    m0 = (N - (w @ (m*m))/N)/(K - 1); sd = np.sqrt(np.maximum((msb - msw)/m0, 0) + msw); return mu, mu - 1.96*sd, mu + 1.96*sd
ci = lambda x: tuple(np.percentile(x, [2.5, 97.5]))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(o): run = max(run, min(1, (len(p) - r)*p[i])); adj[i] = run
    return adj
def contrasts(G, keep=None):
    rows = []
    for c in LOWER:
        for k in PRIM:
            a, b = G[k].xs('c100', level='cond').reindex(R1.image_id).values, G[k].xs(c, level='cond').reindex(R1.image_id).values
            ok = ~np.isnan(a) & ~np.isnan(b); ok = ok if keep is None else ok & keep
            x, y, cc = a[ok], b[ok], code[ok]; d = y - x; bm = mean_b(d, cc, W); lo, hi = ci(bm); mu, l1, l2 = (float(v[0]) for v in ba_b(d, cc, ONE)); _, b1, b2 = ba_b(d, cc, W)
            rows.append({'cond': c, 'biomarker': k, 'n': int(ok.sum()), 'patients': len(set(cc)), 'mean_control': x.mean(), 'change': mu, 'lo': lo, 'hi': hi, 'change_pct': 100*mu/x.mean(), 'm_rep': M_REP[k], 'p': min(1., 2*min((bm <= 0).mean(), (bm >= 0).mean())),
                         'icc': float(icc_b(x, y, cc, ONE)[0]), 'icc_lo': ci(icc_b(x, y, cc, W))[0], 'icc_hi': ci(icc_b(x, y, cc, W))[1], 'loa_lo': l1, 'loa_lo_ci': '%.4g to %.4g' % ci(b1), 'loa_hi': l2, 'loa_hi_ci': '%.4g to %.4g' % ci(b2)})
    T = pd.DataFrame(rows); T['p_holm'] = np.nan
    for c in LOWER: T.loc[T.cond == c, 'p_holm'] = holm(T.loc[T.cond == c, 'p'])
    T['class'] = ['robust' if r.lo >= -r.m_rep and r.hi <= r.m_rep else 'sensitive' if r.p_holm < .05 and abs(r.change) > r.m_rep else 'inconclusive' for r in T.itertuples()]
    return T
def verdict(T):
    g = T.set_index(['cond', 'biomarker']); h1 = all(g.loc[(c, k), 'class'] == 'robust' for c in ('s50', 's880') for k in WID)
    h2 = all(g.loc[('s18', k), 'class'] == 'sensitive' and g.loc[('s18', k), 'change'] < 0 for k in ('vessel_density', 'fractal_dimension')); return {'H1': h1, 'H2': h2}
'''
C3 = r'''# Main analysis (widths in grid units) and sensitivity analyses
fmt = lambda x: f'{x:.4g}'; T = contrasts(GRID); H = verdict(T)
print('Change from the full-size control:'); print(T[['cond', 'biomarker', 'n', 'patients', 'mean_control', 'change', 'lo', 'hi', 'change_pct', 'm_rep', 'p', 'p_holm', 'class']].to_string(index=False, float_format=fmt))
print('\nAgreement with the full-size control:'); print(T[['cond', 'biomarker', 'icc', 'icc_lo', 'icc_hi', 'change', 'loa_lo', 'loa_lo_ci', 'loa_hi', 'loa_hi_ci']].to_string(index=False, float_format=fmt))
print('\nH1 (all three widths robust at s50 and S880):', H['H1'], '| H2 (VD and FD sensitive with a decrease at S18):', H['H2'])
first = np.zeros(len(R1), bool); first[R1.groupby('patient_id').sample(n=1, random_state=2027).index] = True
T_raw, T_one = contrasts(RAW), contrasts(GRID, first)
for name, t in (('without the implausible-value rule', T_raw), ('one image per patient', T_one)):
    print(f'\nSensitivity, {name}:', verdict(t)); print(t[['cond', 'biomarker', 'n', 'change', 'lo', 'hi', 'class', 'icc', 'loa_lo', 'loa_hi']].to_string(index=False, float_format=fmt))
'''
C4 = r'''# Scale and segmentation parts of the change, by size
rows = []
for c in LOWER:
    for k in WID:
        s = np.log((crop.Scale_resolution.xs(c, level='cond')/crop.Scale_resolution.xs('c100', level='cond')).reindex(R1.image_id).values)
        g = np.log((GRID[k].xs(c, level='cond')/GRID[k].xs('c100', level='cond')).reindex(R1.image_id).values); ok = ~np.isnan(g); cc = code[ok]
        pct = lambda x: 100*(np.exp(x) - 1); gb = pct(mean_b(g[ok], cc, W)); tb = pct(mean_b((g + s)[ok], cc, W)); cb = pct(mean_b((g + s)[ok] - np.log(SCALE[c]), cc, W)); f = lambda x, b: '%.2f [%.2f, %.2f]' % (pct(x.mean()), *ci(b))
        rows.append({'cond': c, 'biomarker': k, 'n': int(ok.sum()), 'default AU change %': f((g + s)[ok], tb), 'scale part %': '%.2f' % pct(s[ok].mean()), 'segmentation part %': f(g[ok], gb), 'calibrated AU change %': f((g + s)[ok] - np.log(SCALE[c]), cb)})
S = pd.DataFrame(rows); print('Geometric mean change (%); calibration by the true pixel ratio:'); print(S.to_string(index=False))
'''
C5 = r'''# Relative disc diameter and the disc factors for R6
rel = {}
for c in chunks:
    q = os.path.join(D2, c, 'M2', 'optic_disc_cup', 'raw')
    for f in (os.listdir(q) if os.path.isdir(q) else []):
        m = np.array(Image.open(os.path.join(q, f)).convert('L')) > 0; r = 2*np.sqrt(m.sum()/np.pi)/max(m.shape); rel[(base_id(f), variant(f))] = r if .04 <= r <= .40 else np.nan
R = pd.Series(rel).reindex(key); PX = R*crop.crop; rows = []; FACT = {}
for c in LOWER:
    a, b = (R.xs(x, level='cond').reindex(R1.image_id).values for x in ('c100', c)); ok = ~np.isnan(a) & ~np.isnan(b); d = 100*(b[ok]/a[ok] - 1); lo, hi = ci(mean_b(d, code[ok], W))
    med = 100*(np.nanmedian(b)/np.nanmedian(a) - 1); pa, pb = (np.nanmedian(PX.xs(x, level='cond')) for x in ('c100', c)); FACT[c] = float(pa/pb)
    rows.append({'cond': c, 'n_disc': int(ok.sum()), 'median_rel_control': np.nanmedian(a), 'median_rel': np.nanmedian(b), 'change_of_median_%': med, 'mean_paired_change_%': d.mean(), 'lo': lo, 'hi': hi, 'more_than_5%': bool(abs(med) > 5 or abs(d.mean()) > 5), 'disc_factor': FACT[c], 'true_pixel_factor': 1/SCALE[c], 'factor_error_%': 100*(FACT[c]*SCALE[c] - 1)})
DISC = pd.DataFrame(rows); print(DISC.to_string(index=False, float_format=fmt)); print('usable discs in the control:', int(R.xs('c100', level='cond').notna().sum()))
'''
C6 = r'''# Control compared with the Paper 1 output of the same photographs (JPEG step and software version; not in the protocol)
P1 = pd.concat([pd.read_csv(p + '/ALL_Macular_Features.csv') for p in found['pb02c_outputs']], ignore_index=True); P1['image_id'] = P1.Name.map(base_id); P1 = P1.drop_duplicates('image_id').set_index('image_id').reindex(R1.image_id)
SR1 = pd.read_csv(FRZ/'paper1_set.csv').set_index('image_id').SR.reindex(R1.image_id).values; rows = []
for k, col in PRIM.items():
    a = pd.to_numeric(P1[col], errors='coerce').values/(SR1 if k in WID else 1); b = RAW[k].xs('c100', level='cond').reindex(R1.image_id).values; ok = ~np.isnan(a) & ~np.isnan(b); d = b[ok] - a[ok]; lo, hi = ci(mean_b(d, code[ok], W))
    rows.append({'biomarker': k, 'n': int(ok.sum()), 'mean_paper1': a[ok].mean(), 'change': d.mean(), 'lo': lo, 'hi': hi, 'change_pct': 100*d.mean()/a[ok].mean(), 'm_rep': M_REP[k], 'icc': float(icc_b(a[ok], b[ok], code[ok], ONE)[0])})
V = pd.DataFrame(rows); print(V.to_string(index=False, float_format=fmt))
for n, t in (('r1_main', T), ('r1_no_bounds', T_raw), ('r1_one_image', T_one), ('r1_split', S), ('r1_disc', DISC), ('r1_control_vs_paper1', V)): t.to_csv(OUT/f'{n}.csv', index=False)
json.dump({'H1': bool(H['H1']), 'H2': bool(H['H2']), 'disc_factor': FACT}, open(OUT/'r1_summary.json', 'w'), indent=1); print('written', sorted(os.listdir(OUT)))
'''
C2 = C2.replace("np.bincount(rng.integers(0, 1, 0), minlength=len(up)) + ", "")
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.rstrip('\n').splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd10: analysis of R1, controlled downsampling (CPU)\n', 'Protocol Sections 5 and 12. Prints group results only.']}] + [code(c) for c in (C1, C2, C3, C4, C5, C6)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
if __name__ == '__main__': (ROOT/'notebooks'/'pd10_r1_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
