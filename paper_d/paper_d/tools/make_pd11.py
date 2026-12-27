"""Builds notebooks/pd11_main_analysis_cpu.ipynb: experiments R6, R4 and R3 (protocol Sections 7, 8, 10 and 12)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Inputs
import os, sys, json, time, pathlib
import numpy as np, pandas as pd
from PIL import Image
T0 = time.time(); INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pd11_outputs'); OUT.mkdir(parents=True, exist_ok=True); B, MIX, MIX_POINT = 2000, 10, 1000
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__)
WANT = {'pd01_outputs', 'pd10_outputs', 'pb02c_outputs', 'seg_orig', 'seg_common', 'seg_r6', *(f'm3_seg_{s}_{i}' for s, n in (('orig', 3), ('common', 3), ('r6', 2)) for i in range(n))}
found = {k: [] for k in WANT}
for root, dirs, _ in os.walk(INP):
    for d in dirs:
        if d in WANT: found[d].append(os.path.join(root, d))
    dirs[:] = [d for d in dirs if d not in WANT and d != 'fundus_photos' and not d.startswith('chunk')]
assert all(found.values()), [k for k, v in found.items() if not v]
stem = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]; base_id = lambda n: stem(n).split('__')[0]; variant = lambda n: stem(n).split('__')[1] if '__' in stem(n) else 'orig'
FRZ = pathlib.Path(found['pd01_outputs'][0]); frz = json.load(open(FRZ/'freeze.json')); GROUP = {g['grp']: g for g in frz['groups']}
FACT = json.load(open(found['pd10_outputs'][0] + '/r1_summary.json'))['disc_factor']; R1_CHANGE = pd.read_csv(found['pd10_outputs'][0] + '/r1_main.csv').set_index(['cond', 'biomarker']).change
COL = {'vessel_density': 'Vessel_density', 'fractal_dimension': 'Fractal_dimension', 'mean_width': 'Average_width', 'arteriolar_width': 'Artery_Average_width', 'venular_width': 'Vein_Average_width', 'crae': 'CRAE_Knudtson_zone_b', 'crve': 'CRVE_Knudtson_zone_b'}
PRIM = list(COL)[:5]; WID = PRIM[2:]; SCALED = WID + ['crae', 'crve']
def add_id(t): return t.assign(image_id=t.Name.map(base_id), cond=t.Name.map(variant))
def load(stage, parts):
    f = add_id(pd.concat([pd.read_csv(found[f'm3_seg_{stage}_{i}'][0] + '/ALL_Macular_Features.csv') for i in range(parts)], ignore_index=True)).set_index(['image_id', 'cond'])
    q = add_id(pd.concat([pd.read_csv(found[f'm3_seg_{stage}_{i}'][0] + '/ALL_results_ensemble.csv') for i in range(parts)], ignore_index=True)).set_index(['image_id', 'cond'])
    d = found['seg_' + stage][0]; c = add_id(pd.concat([pd.read_csv(os.path.join(d, x, 'M0', 'crop_info.csv')) for x in sorted(os.listdir(d)) if os.path.isdir(os.path.join(d, x))], ignore_index=True)).set_index(['image_id', 'cond'])
    assert f.index.is_unique and q.index.is_unique and c.index.is_unique and f.index.isin(c.index).all()
    t = pd.DataFrame({k: pd.to_numeric(f[v], errors='coerce') for k, v in COL.items()}).reindex(c.index); t['SR'], t['grade'] = c.Scale_resolution, q.Prediction.astype(int); return t
S_ORIG, S_COM, S_R6 = load('orig', 3), load('common', 3), load('r6', 2)
pf = pd.concat([pd.read_csv(p + '/ALL_Macular_Features.csv') for p in found['pb02c_outputs']], ignore_index=True); pf = add_id(pf).drop_duplicates('image_id').set_index('image_id'); P1 = pd.read_csv(FRZ/'paper1_set.csv').set_index('image_id')
T_P1 = pd.DataFrame({k: pd.to_numeric(pf[v], errors='coerce') for k, v in COL.items()}).reindex(P1.index); T_P1['SR'], T_P1['grade'] = P1.SR, 0
HELD = pd.read_csv(FRZ/'heldout.csv').set_index('image_id'); R6 = pd.read_csv(FRZ/'r6_set.csv').set_index('image_id')
def grid(t):
    g = t.copy()
    for k in SCALED: g[k] = t[k]/t.SR
    return g
LO, HI = ({k: frz['margins'][k][e] for k in PRIM} for e in ('lo', 'hi'))
def bounded(g):
    g = g.copy()
    for k in PRIM: g[k] = g[k].where(g[k].between(LO[k], HI[k]))
    return g
print('rows', {'orig': len(S_ORIG), 'common': len(S_COM), 'r6': len(S_R6), 'paper1': len(T_P1)}, '| R6 disc factors', {k: round(v, 4) for k, v in FACT.items()})
'''
C2 = r'''# R6 table: every image at full size, S880 and S18
SIZES = ['s880', 's18']; h = R6.set == 'heldout'
def pick(size):
    a = S_COM.xs('common', level='cond') if size == 's880' else S_R6.xs('s18', level='cond'); b = S_R6.xs(size, level='cond'); return pd.concat([a.reindex(R6.index[h]), b.reindex(R6.index[~h])]).reindex(R6.index)
FULL = pd.concat([S_ORIG.xs('orig', level='cond').reindex(R6.index[h]), T_P1.reindex(R6.index[~h])]).reindex(R6.index); LOW = {s: pick(s) for s in SIZES}
assert FULL.SR.notna().all() and all(LOW[s].SR.notna().all() for s in SIZES)
print('median ratio of scale factors, reduced / full:', {s: round(float((LOW[s].SR/FULL.SR).median()), 4) for s in SIZES})
keep = (FULL.grade != 2).values; R6, FULL, LOW = R6[keep], FULL[keep], {s: LOW[s][keep] for s in SIZES}
print('originals graded reject and excluded:', int((~keep).sum()))
N = []
for s in SIZES:
    f, l = bounded(grid(FULL)), bounded(grid(LOW[s])); ok = f.arteriolar_width.notna() & l.arteriolar_width.notna()
    for g in ('heldout', 'paper1', 'both'): m = (R6.set == g) | (g == 'both'); N.append({'size': s, 'source': g, 'images': int(m.sum()), 'patients': R6[m].patient_id.nunique(), 'usable arteriolar pairs': int((ok & m).sum()), 'patients with a pair': R6[ok & m].patient_id.nunique()})
print(pd.DataFrame(N).to_string(index=False)); print('age mean %.1f, SD %.1f' % (R6.age.mean(), R6.age.std()))
'''
C3 = r'''# R6 engine: mixtures by patient, five ways of handling them, bias against the full-resolution coefficient
SHARES, GAPS = (.05, .10, .25), (0, 15, 25); SETTINGS = [(p, g) for p in SHARES for g in GAPS]; MAIN = SETTINGS.index((.10, 25)); TARGETS = [(s, k) for s in SIZES for k in PRIM]; HOW = ['a_default', 'b_disc', 'c_size_division', 'd_size_adjusted', 'e_common', 'scale_only']
class Data:
    def __init__(self, keep=None, rule=True):
        k = np.ones(len(R6), bool) if keep is None else keep; r = R6[k]; self.r = r; self.age = r.age.values.astype(float); cut = bounded if rule else (lambda x: x)
        self.X = np.c_[np.ones(len(r)), (self.age - 60)/10, r[['female', 'diabetes', 'any_dr', 'hypertension']].values.astype(float)]; self.XX = np.einsum('ni,nj->nij', self.X, self.X).reshape(len(r), -1)
        self.up, code = np.unique(r.patient_id.values, return_inverse=True); self.rows = [np.where(code == i)[0] for i in range(len(self.up))]
        fa, fg, la, lb, lg, ls, ok = [], [], [], [], [], [], []
        for s, b in TARGETS:
            G, L = cut(grid(FULL[k])), cut(grid(LOW[s][k])); g, l = G[b].values, L[b].values; o = ~np.isnan(g) & ~np.isnan(l); w = b in WID; sf, sl = (FULL[k].SR.values, LOW[s][k].SR.values) if w else (1., 1.)
            for lst, v in ((fa, g*sf), (fg, g), (la, l*sl), (lb, l*sl*(FACT[s] if w else 1)), (lg, l), (ls, g*sl)): lst.append(np.where(o, v, 0))
            ok.append(o)
        self.FA, self.FG, self.LG, self.OK = np.array(fa).T, np.array(fg).T, np.array(lg).T, np.array(ok).T.astype(float); self.D = np.hstack([np.array(la).T - self.FA, np.array(lb).T - self.FA, self.LG - self.FG, np.array(ls).T - self.FA])
def choose(z, cnt, age_sum, n_low, gap, rng):
    g = rng.gumbel(size=len(z)); tot_n, tot_a = cnt.sum(), age_sum.sum()
    def cut(m): s = np.argsort(m*z - g); c = np.cumsum(cnt[s]); j = np.searchsorted(c, n_low) + 1; a = age_sum[s[:j]].sum(); return s[:j], (tot_a - a)/(tot_n - c[j-1]) - a/c[j-1]
    if gap == 0: return cut(0.)
    lo, hi = 0., 40.
    for _ in range(14):
        m = (lo + hi)/2; s, got = cut(m)
        if got < gap: lo = m
        else: hi = m
    return cut(hi)
def coefficients(D, draw, rng, n_mix, settings=SETTINGS):
    """Age coefficient in % of the mean per decade. Returns reference (target x 2 units) and corrected values (setting x mixture x target x method)."""
    rows = np.concatenate([D.rows[i] for i in draw]); cnt = np.array([len(D.rows[i]) for i in draw]); unit = np.repeat(np.arange(len(draw)), cnt); X, ok, age = D.X[rows], D.OK[rows], D.age[rows]; FA, FG, LG, DD = D.FA[rows], D.FG[rows], D.LG[rows], D.D[rows]; T = len(TARGETS)
    n = ok.sum(0); inv = np.linalg.inv((ok.T @ D.XX[rows]).reshape(T, X.shape[1], -1)); r = inv[:, 1]; xa, xg, xl = X.T @ FA, X.T @ FG, X.T @ LG; b = lambda xy: np.einsum('tj,jt->t', r, xy)
    ref = np.c_[100*b(xa)/(FA.sum(0)/n), 100*b(xg)/(FG.sum(0)/n)]; common = 100*b(xl)/(LG.sum(0)/n); age_sum = np.bincount(unit, age); z = age_sum/cnt; z = (z - z.mean())/z.std(); out = np.empty((len(settings), n_mix, T, len(HOW))); info = np.empty((len(settings), n_mix, 2))
    for i, (p, gap) in enumerate(settings):
        for j in range(n_mix):
            u, got = choose(z, cnt, age_sum, p*len(rows), gap, rng); f = np.zeros(len(draw), bool); f[u] = True; m = np.where(f[unit])[0]; Xm, okm, Dm = X[m], ok[m], DD[m]; info[i, j] = len(m)/len(rows), got
            xd, sd = (Xm.T @ Dm).reshape(-1, 4, T), Dm.sum(0).reshape(4, T)
            for q, (h_, base, tot) in enumerate(((0, xa, FA), (1, xa, FA), (2, xg, FG), (5, xa, FA))): out[i, j, :, h_] = 100*b(base + xd[:, q])/((tot.sum(0) + sd[q])/n)
            xy = xg + xd[:, 2]; g = Xm.T @ okm; ig = np.einsum('tij,jt->ti', inv, g); full = np.einsum('tij,jt->ti', inv, xy); gam = (LG[m].sum(0) - (g.T*full).sum(1))/(okm.sum(0) - (g.T*ig).sum(1))
            out[i, j, :, 3] = 100*(full[:, 1] - ig[:, 1]*gam)/((FG.sum(0) + sd[2])/n); out[i, j, :, 4] = common
    return ref, out, info
UNIT = np.array([0, 0, 1, 1, 1, 0])   # reference in the unit of each method: 0 AutoMorph units, 1 grid units
def bias(ref, out): return out - ref[:, UNIT]
def run(D, settings=SETTINGS, label=''):
    ref, out, info = coefficients(D, np.arange(len(D.up)), np.random.default_rng([11, 0]), MIX_POINT, settings); e = bias(ref, out); rs = np.random.default_rng(11); bb, cb, rb = [], [], []
    for i in range(B): draw = np.searchsorted(D.up, rs.choice(D.up, len(D.up))); r_, o_, _ = coefficients(D, draw, np.random.default_rng([11, i + 1]), MIX, settings); bb.append(bias(r_, o_).mean(1)); cb.append(o_.mean(1)); rb.append(r_)
    print(label, '| images', len(D.r), '| patients', len(D.up), '| minutes', round((time.time() - T0)/60, 1), flush=True)
    return {'ref': ref, 'coef': out.mean(1), 'bias': e.mean(1), 'single': e, 'info': info, 'b_bias': np.array(bb), 'b_coef': np.array(cb), 'b_ref': np.array(rb), 'settings': settings}
def interval(x, level): a = (100 - level)/2; return np.percentile(x, [a, 100 - a], axis=0)
def label(lo, hi, m=.5): return 'works' if lo >= -m and hi <= m else 'fails' if lo > m or hi < -m else 'inconclusive'
def table(R, targets=TARGETS, how=HOW[:5]):
    rows = []
    for i, (p, g) in enumerate(R['settings']):
        for t, (s, k) in enumerate(TARGETS):
            if (s, k) not in targets: continue
            for q, name in enumerate(HOW):
                if name not in how or (k not in WID and name in ('b_disc', 'c_size_division')): continue
                x = R['b_bias'][:, i, t, q]; lo, hi = interval(x, 98.75); l95, h95 = interval(x, 95); c = interval(R['b_coef'][:, i, t, q], 95); sp = R['single'][i, :, t, q]
                rows.append({'size': s, 'biomarker': k, 'share': p, 'target_gap': g, 'gap': R['info'][i, :, 1].mean(), 'method': name, 'reference': R['ref'][t, UNIT[q]], 'coefficient': R['coef'][i, t, q], 'coef_lo95': c[0], 'coef_hi95': c[1], 'bias': R['bias'][i, t, q], 'lo98.75': lo, 'hi98.75': hi, 'lo95': l95, 'hi95': h95, 'class': label(lo, hi), 'class_0.25': label(lo, hi, .25), 'class_1.0': label(lo, hi, 1.), 'single_mixture_sd': sp.std()})
    return pd.DataFrame(rows)
fmt = lambda x: f'{x:.3f}'
'''
C4 = r'''# R6 main result (H4) and all settings
D_ALL = Data(); R_ALL = run(D_ALL, label='R6, all images'); T_ALL = table(R_ALL); T_ALL.to_csv(OUT/'r6_all.csv', index=False)
print('achieved share and age gap, mean over mixtures:'); print(pd.DataFrame([{'share': p, 'target gap': g, 'share reached': i[:, 0].mean(), 'gap reached': i[:, 1].mean()} for (p, g), i in zip(SETTINGS, R_ALL['info'])]).to_string(index=False, float_format=fmt))
is_main = lambda t: (t.share == .10) & (t.target_gap == 25)
M = T_ALL[is_main(T_ALL) & (T_ALL.biomarker == 'arteriolar_width')]
for t, (s, k) in enumerate(TARGETS):
    if k == 'arteriolar_width': print(f'reference, {s} image set, % of mean per decade:', ', '.join('%s %.3f [%.3f, %.3f]' % (n, R_ALL['ref'][t, u], *interval(R_ALL['b_ref'][:, t, u], 95)) for u, n in enumerate(('AutoMorph units', 'grid units'))))
print('\nH4, arteriolar width, 10% reduced copies, 25-year target gap (percentage points per decade):'); print(M[['size', 'method', 'gap', 'coefficient', 'bias', 'lo98.75', 'hi98.75', 'class', 'class_0.25', 'class_1.0', 'single_mixture_sd']].to_string(index=False, float_format=fmt))
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run_ = 0
    for r, i in enumerate(o): run_ = max(run_, min(1, (len(p) - r)*p[i])); adj[i] = run_
    return adj
rows = []
for t, (s, k) in enumerate(TARGETS):
    if k != 'arteriolar_width': continue
    ab, pt = np.abs(R_ALL['b_bias'][:, MAIN, t]), np.abs(R_ALL['bias'][MAIN, t]); new = []
    for i in range(1, 5):
        for j in range(i + 1, 5): d = ab[:, i] - ab[:, j]; lo, hi = interval(d, 95); new.append({'size': s, 'pair': f'{HOW[i]} minus {HOW[j]}', 'difference in absolute bias': pt[i] - pt[j], 'lo95': lo, 'hi95': hi, 'p': min(1., 2*min((d <= 0).mean(), (d >= 0).mean()))})
    for n_, q in zip(new, holm([n_['p'] for n_ in new])): n_['p_holm'] = q
    rows += new
PAIR = pd.DataFrame(rows); PAIR.to_csv(OUT/'r6_pairs.csv', index=False); print('\nPairwise comparison of absolute bias, main setting:'); print(PAIR.to_string(index=False, float_format=fmt))
def compact(T):
    c = {'works': 'W', 'fails': 'F', 'inconclusive': '?'}; t = T.assign(cell=['%.2f [%.2f, %.2f] %s' % (a, b_, d, c[e]) for a, b_, d, e in zip(T.bias, T['lo98.75'], T['hi98.75'], T['class'])])
    return t.pivot(index=['biomarker', 'size', 'share', 'target_gap'], columns='method', values='cell').fillna('')
print('\nAll settings, bias [98.75% CI], W works, F fails, ? inconclusive:'); print(compact(T_ALL).to_string())
'''
C5 = r'''# R6 sensitivity: held-out images only, images that pass at both sizes, no implausible-value rule
R_H = run(Data(keep=(R6.set == 'heldout').values), label='held-out images only'); T_H = table(R_H); T_H.to_csv(OUT/'r6_heldout.csv', index=False)
art = lambda T, s: T[is_main(T) & (T.biomarker == 'arteriolar_width') & (T['size'] == s)]; show = ['size', 'method', 'reference', 'bias', 'lo98.75', 'hi98.75', 'class']
print('Held-out only, main setting:'); print(pd.concat([art(T_H, s) for s in SIZES])[show].to_string(index=False, float_format=fmt)); print('\nHeld-out only, arteriolar width, all settings:'); print(compact(T_H[T_H.biomarker == 'arteriolar_width']).to_string())
for name, args in (('pass', None), ('no_bounds', {'rule': False})):
    parts = []
    for s in (SIZES if args is None else ['both']):
        d = Data(keep=(LOW[s].grade != 2).values) if args is None else Data(**args); r = run(d, [(.10, 25)], f'{name}, {s}'); t = table(r); parts += [art(t, s)] if args is None else [art(t, x) for x in SIZES]
    t = pd.concat(parts); t.to_csv(OUT/f'r6_{name}.csv', index=False); print({'pass': 'Only images whose copy is not graded reject:', 'no_bounds': 'Without the implausible-value rule:'}[name]); print(t[show].to_string(index=False, float_format=fmt))
rows = []
for m in HOW[1:5]:
    c = [M[(M['size'] == s) & (M.method == m)].iloc[0] for s in SIZES]; o = T_ALL[(T_ALL.biomarker == 'arteriolar_width') & (T_ALL.method == m) & ~is_main(T_ALL)]
    rows.append({'method': m, 's880': c[0]['class'], 's18': c[1]['class'], 'other settings that work': int((o['class'] == 'works').sum()), 'of': len(o), 'mean CI width': np.mean([x['hi98.75'] - x['lo98.75'] for x in c])})
REC = pd.DataFrame(rows); print('\nRecommendation table:'); print(REC.to_string(index=False, float_format=fmt)); both = REC[(REC.s880 == 'works') & (REC.s18 == 'works')].sort_values(['other settings that work', 'mean CI width'], ascending=[False, True])
print('works at both sizes in the main setting:', list(both.method) or 'none')
rows = []
for t, (s, k) in enumerate(TARGETS):
    if k not in WID: continue
    for i in (range(len(SETTINGS)) if k == 'arteriolar_width' else [MAIN]):
        a, sc = R_ALL['b_bias'][:, i, t, 0], R_ALL['b_bias'][:, i, t, 5]; p = R_ALL['bias'][i, t]; f = lambda v, x: '%.3f [%.3f, %.3f]' % (v, *interval(x, 95)); rows.append({'size': s, 'biomarker': k, 'share': SETTINGS[i][0], 'gap': SETTINGS[i][1], 'bias, default AU': f(p[0], a), 'scale part': f(p[5], sc), 'segmentation part': f(p[0] - p[5], a - sc)})
SPLIT = pd.DataFrame(rows); SPLIT.to_csv(OUT/'r6_split.csv', index=False); print('\nSource of the bias in default AU (95% CI):'); print(SPLIT.to_string(index=False))
rows = []
for t, (s, k) in enumerate(TARGETS):
    if k != 'arteriolar_width': continue
    for q in range(5):
        rf = interval(R_ALL['b_ref'][:, t, UNIT[q]], 95); c = interval(R_ALL['b_coef'][:, MAIN, t, q], 95); v, r0 = R_ALL['coef'][MAIN, t, q], R_ALL['ref'][t, UNIT[q]]; ab = interval(np.abs(R_ALL['b_bias'][:, MAIN, t, q]), 95)
        rows.append({'size': s, 'method': HOW[q], 'reference': '%.3f [%.3f, %.3f]' % (r0, *rf), 'coefficient': '%.3f [%.3f, %.3f]' % (v, *c), 'absolute error': '%.3f [%.3f, %.3f]' % (abs(v - r0), *ab), 'same sign': bool(np.sign(v) == np.sign(r0)), 'reference excludes 0': bool(rf[0]*rf[1] > 0), 'coefficient excludes 0': bool(c[0]*c[1] > 0)})
AR = pd.DataFrame(rows); AR.to_csv(OUT/'r6_recovery.csv', index=False); print('\nAssociation recovery, main setting (95% CI):'); print(AR.to_string(index=False))
'''
C6 = r'''# R6: recovery of single measurements, calibre summaries, quality grades
up, code = np.unique(R6.patient_id.values, return_inverse=True); rs = np.random.default_rng(11); W = np.array([np.bincount(np.searchsorted(up, rs.choice(up, len(up))), minlength=len(up)) for _ in range(B)], float); ONE = np.ones((1, len(up)))
def bysum(x, w, c): return w @ np.bincount(c, x, minlength=len(up))
def mean_b(d, c, w): return bysum(d, w, c)/bysum(np.ones(len(d)), w, c)
def icc_b(a, b, c, w):
    n = bysum(np.ones(len(a)), w, c); m = (a + b)/2; g = bysum(m, w, c)/n; ma, mb = bysum(a, w, c)/n, bysum(b, w, c)/n
    msr = 2*(bysum(m*m, w, c) - n*g*g)/(n - 1); msc = n*((ma - g)**2 + (mb - g)**2); d = a - b; mse = (bysum(d*d, w, c) - n*(ma - mb)**2)/2/(n - 1); return (msr - mse)/(msr + mse + 2*(msc - mse)/n)
def ba_b(d, c, w):
    m = np.bincount(c, minlength=len(up)).astype(float); s = np.bincount(c, d, minlength=len(up)); q = np.bincount(c, d*d, minlength=len(up)); mp = np.where(m > 0, m, 1); n, k = w @ m, w @ (m > 0).astype(float); mu = (w @ s)/n
    msb = ((w @ (s*s/mp)) - n*mu*mu)/(k - 1); msw = np.where(n > k, (w @ (q - s*s/mp))/np.where(n > k, n - k, 1), 0); m0 = (n - (w @ (m*m))/n)/(k - 1); sd = np.sqrt(np.maximum((msb - msw)/m0, 0) + msw); return mu, mu - 1.96*sd, mu + 1.96*sd
def slope_b(d, m, c, w): n = bysum(np.ones(len(d)), w, c); sm, sd = bysum(m, w, c), bysum(d, w, c); return (bysum(m*d, w, c) - sm*sd/n)/(bysum(m*m, w, c) - sm*sm/n)
f3 = lambda v, x: '%.4g [%.4g, %.4g]' % (v, *interval(x, 95))
def agree(x, y, cc, tag, first=None):
    ok = ~np.isnan(x) & ~np.isnan(y); ok = ok if first is None else ok & first; x, y, c = x[ok], y[ok], cc[ok]; d, m, pc = y - x, (x + y)/2, 100*(y/x - 1); a, b_ = ba_b(d, c, ONE), ba_b(d, c, W)
    return {**tag, 'n': int(ok.sum()), 'patients': len(set(c)), 'ICC': f3(icc_b(x, y, c, ONE)[0], icc_b(x, y, c, W)), 'mean difference': f3(a[0][0], b_[0]), 'lower limit': f3(a[1][0], b_[1]), 'upper limit': f3(a[2][0], b_[2]), 'slope on mean': f3(slope_b(d, m, c, ONE)[0], slope_b(d, m, c, W)), 'mean % difference': f3(pc.mean(), mean_b(pc, c, W))}
one = np.zeros(len(R6), bool); one[R6.reset_index().groupby('patient_id').sample(n=1, random_state=2027).index] = True; REC_M, REC_1 = [], []
for s in SIZES:
    f, l = bounded(grid(FULL)), bounded(grid(LOW[s]))
    for k in PRIM:
        for name in (['default AU', 'disc normalised', 'divided by image size'] if k in WID else ['no unit']):
            x = f[k]*(FULL.SR if name in ('default AU', 'disc normalised') else 1); y = l[k]*(LOW[s].SR*(FACT[s] if name == 'disc normalised' else 1) if name in ('default AU', 'disc normalised') else 1)
            REC_M.append(agree(x.values, y.values, code, {'size': s, 'biomarker': k, 'copy': name})); REC_1.append(agree(x.values, y.values, code, {'size': s, 'biomarker': k, 'copy': name}, one))
REC_M, REC_1 = pd.DataFrame(REC_M), pd.DataFrame(REC_1); REC_M.to_csv(OUT/'r6_agreement.csv', index=False); REC_1.to_csv(OUT/'r6_agreement_one_image.csv', index=False)
print('Reduced copy against its own original (95% CI):'); print(REC_M.to_string(index=False)); print('\nOne image per patient:'); print(REC_1[['size', 'biomarker', 'copy', 'n', 'ICC', 'mean difference', 'lower limit', 'upper limit']].to_string(index=False)); rows = []
for s in SIZES:
    for k in ('crae', 'crve', 'avr'):
        val = lambda t: (t.crae/t.crve if k == 'avr' else t[k]); x, y = val(FULL).values, val(LOW[s]).values; ok = ~np.isnan(x) & ~np.isnan(y); r = FACT[s]; q = 100*(y[ok]/x[ok] - 1); g = 100*(y[ok]/LOW[s].SR.values[ok]/(x[ok]/FULL.SR.values[ok]) - 1)
        rows.append({'size': s, 'summary': k.upper(), 'available, full': int((~np.isnan(x)).sum()), 'available, copy': int((~np.isnan(y)).sum()), 'pairs': int(ok.sum()), 'mean % change, no correction': f3(q.mean(), mean_b(q, code[ok], W)), 'disc normalised': '' if k == 'avr' else '%.2f' % (100*(y[ok]*r/x[ok] - 1)).mean(), 'divided by image size': '' if k == 'avr' else '%.2f' % g.mean()})
print('\nCalibre summaries, zone B (descriptive):'); print(pd.DataFrame(rows).to_string(index=False)); rows, who = [], []
for s in SIZES:
    rej = (LOW[s].grade == 2).values; l = bounded(grid(LOW[s])); f = bounded(grid(FULL)); bad = (l[WID].isna().any(axis=1)).values
    rows.append({'size': s, 'copies': len(rej), 'graded reject': int(rej.sum()), 'reject %': f3(100*rej.mean(), 100*mean_b(rej.astype(float), code, W)), 'missing or implausible width': int(bad.sum()), 'width %': f3(100*bad.mean(), 100*mean_b(bad.astype(float), code, W)), 'same in the originals': int(f[WID].isna().any(axis=1).sum())})
    for n_, m in (('rejected', rej), ('others', ~rej)): who.append({'size': s, 'copies': n_, 'images': int(m.sum()), 'age': R6[m].age.mean(), 'female': R6[m].female.mean(), 'diabetes': R6[m].diabetes.mean(), 'any DR': R6[m].any_dr.mean()})
print('\nQuality rejection and failure:'); print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(who).to_string(index=False, float_format=fmt))
'''
C7 = r'''# R4: random groups with no true difference; reduced copies in one group only
f = bounded(grid(FULL)); pat = lambda v, ok: pd.Series(np.where(ok, v, np.nan)).groupby(code).mean().values; rows = []
def tests(Y, G, L=None):
    """Difference between groups in % of the mean, with an HC1 standard error; L adds an indicator for reduced copies."""
    n = len(Y); Z = np.c_[np.ones(n), G] if L is None or L.sum() == 0 else np.c_[np.ones(n), G, L]; A = np.linalg.inv(Z.T @ Z); b = A @ (Z.T @ Y); e = Y - Z @ b; V = A @ ((Z*(e*e)[:, None]).T @ Z) @ A*n/(n - Z.shape[1]); return 100*b[1]/Y.mean(), abs(b[1]/np.sqrt(V[1, 1])) > 1.959964
for s in SIZES:
    l = bounded(grid(LOW[s])); ok = (f.arteriolar_width.notna() & l.arteriolar_width.notna()).values; a, g, sr, sl = f.arteriolar_width.values, l.arteriolar_width.values, FULL.SR.values, LOW[s].SR.values
    fa, fg, la, lg = pat(a*sr, ok), pat(a, ok), pat(g*sl, ok), pat(g, ok); u = ~np.isnan(fa); fa, fg, la, lg = fa[u], fg[u], la[u], lg[u]; n = len(fa); rg = np.random.default_rng(11); keep_ = {(p, m): [] for p in (0, .05, .10, .25, .50) for m in HOW[:5]}
    for _ in range(2000):
        o = rg.permutation(n); G = np.zeros(n); G[o[:n//2]] = 1
        for p in (0, .05, .10, .25, .50):
            L = np.zeros(n); L[o[:round(p*(n//2))]] = 1; m = L == 1
            for name, y, x in (('a_default', np.where(m, la, fa), None), ('b_disc', np.where(m, la*FACT[s], fa), None), ('c_size_division', np.where(m, lg, fg), None), ('d_size_adjusted', np.where(m, lg, fg), L), ('e_common', lg, None)): keep_[(p, name)].append(tests(y, G, x))
    for (p, m), v in keep_.items(): v = np.array(v, float); rows.append({'size': s, 'patients': n, 'share in one group': p, 'method': m, 'mean false difference %': v[:, 0].mean(), 'false positives %': 100*v[:, 1].mean()})
R4 = pd.DataFrame(rows); R4.to_csv(OUT/'r4.csv', index=False); P4 = R4.assign(cell=['%.2f%% (%.1f)' % x for x in zip(R4['mean false difference %'], R4['false positives %'])]).pivot(index=['size', 'share in one group'], columns='method', values='cell')
print('R4, mean false difference in arteriolar width and (false positives, %), 2,000 repetitions, patients', R4.groupby('size').patients.first().to_dict()); print(P4.to_string())
'''
C8 = r'''# R3: the age association in the held-out images and in the Paper 1 set
LOWG = 'Canon 951x874'; COV = ['age10', 'female', 'diabetes', 'any_dr', 'hypertension']; PXF = {g: v['px_mm']/.008 for g, v in GROUP.items()}; REFD = GROUP['Canon 2984x2304']['disc_px']
def disc_px(ids, sr):
    d = found['seg_orig'][0]; loc = {}
    for c in sorted(os.listdir(d)):
        q = os.path.join(d, c, 'M2', 'optic_disc_cup', 'raw')
        if os.path.isdir(q): loc.update({base_id(x): os.path.join(q, x) for x in os.listdir(q)})
    out = []
    for i, r in zip(ids, sr): m = np.array(Image.open(loc[i]).convert('L')) > 0 if i in loc else np.zeros((1, 1), bool); v = 2*np.sqrt(m.sum()/np.pi)/max(m.shape); out.append(v*r*912/8 if .04 <= v <= .40 else np.nan)
    return np.array(out)
class Assoc:
    def __init__(self, info, feat, common=None):
        full = feat.reindex(info.index); ok = (info.complete.astype(bool) & (full.grade != 2) & full.SR.notna()).values; self.i = info[ok]; self.f = full[ok]; self.g = bounded(grid(self.f)); self.com = None if common is None else bounded(grid(common.reindex(self.i.index)))
        self.up, self.code = np.unique(self.i.patient_id.values, return_inverse=True); rs = np.random.default_rng(11); self.W = np.array([np.bincount(np.searchsorted(self.up, rs.choice(self.up, len(self.up))), minlength=len(self.up)) for _ in range(B)], float)
        self.base = np.c_[np.ones(len(self.i)), (self.i.age - 60)/10, self.i[COV[1:]].values.astype(float)]; self.cam = self.i.nikon.values.astype(float); self.grp = self.i.grp.values; self.px = np.array([PXF[g] for g in self.grp]); self.low = self.grp == LOWG
        gs = [g for g in np.unique(self.grp) if g != 'Canon 2984x2304']; self.dum = np.column_stack([(self.grp == g).astype(float) for g in gs])
    def fit(self, y, extra, keep=None):
        ok = ~np.isnan(y) if keep is None else ~np.isnan(y) & keep; Z = np.c_[self.base, extra][ok]; p = Z.shape[1]; c, yy = self.code[ok], y[ok]; P = len(self.up); s = lambda v: np.bincount(c, v, minlength=P)
        A = np.column_stack([s(Z[:, i]*Z[:, j]) for i in range(p) for j in range(p)]); b = np.column_stack([s(Z[:, i]*yy) for i in range(p)]); sy, sn = s(yy), s(np.ones(len(yy))); out = []
        for w in (np.ones((1, P)), self.W): out.append(100*np.einsum('rij,rj->ri', np.linalg.pinv((w @ A).reshape(-1, p, p), rcond=1e-10, hermitian=True), w @ b)/((w @ sy)/(w @ sn))[:, None])
        return out[0][0], out[1], int(ok.sum()), len(set(c))
def analyse(A, k, disc=None):
    g = A.g[k].values; sr = A.f.SR.values; au = g*sr; cal = au*A.px; cam = A.cam[:, None]; no = ~A.low; z = lambda v: np.where(A.low, v, 1.); shift = g - np.where(A.low, R1_CHANGE[('s880', k)], 0)
    m = {'default AU': (au, cam), 'grid units (divided by image size)': (g, cam), 'disc-calibrated AU': (cal, cam), 'adjusted for image-size group': (g, A.dum), 'default AU, without 951x874': (au, cam, no), 'grid units, without 951x874': (g, cam, no), 'disc-calibrated AU, without 951x874': (cal, cam, no), 'adjusted, without 951x874': (g, A.dum, no),
         'calibrated, 951x874 pixel size +10%': (cal*z(1.1), cam), 'calibrated, 951x874 pixel size -10%': (cal*z(.9), cam), 'grid units, R1 change removed': (shift, cam), 'calibrated, R1 change removed': (shift*sr*A.px, cam)}
    if disc is not None: m['disc calibration of each image'] = (au*REFD/disc, cam)
    if A.com is not None: m['common resolution'] = (A.com[k].values, cam)
    return {n: A.fit(*v) for n, v in m.items()}
H = Assoc(HELD, S_ORIG.xs('orig', level='cond'), S_COM.xs('common', level='cond')); P = Assoc(P1, T_P1); print('held-out images', len(HELD), '| originals graded reject', int((S_ORIG.grade == 2).sum()), '| complete cases used', len(H.i), 'images', len(H.up), 'patients | Paper 1 set', len(P.i), 'images', len(P.up), 'patients')
print(pd.DataFrame({'held-out': H.i.groupby('grp').size(), 'held-out patients': H.i.groupby('grp').patient_id.nunique(), 'mean age': H.i.groupby('grp').age.mean().round(1), 'Paper 1 set': P.i.groupby('grp').size()}).to_string()); n_low = H.i[H.low].patient_id.nunique(); print('951x874 patients in the held-out analysis:', n_low, '(minimum 30)')
DH = disc_px(H.i.index, H.f.SR.values); DP = P1.disc_px.reindex(P.i.index).values; print('usable discs, held-out:', int((~np.isnan(DH)).sum()), '| minutes', round((time.time() - T0)/60, 1)); RES = {(n, k): analyse(A, k, d) for n, A, d in (('held-out', H, DH), ('Paper 1 set', P, DP)) for k in ['arteriolar_width', 'venular_width', 'mean_width']}
rows = [{'set': n, 'biomarker': k, 'model': m, 'images': v[2], 'patients': v[3], 'covariate': c, 'pct': v[0][j], 'lo': interval(v[1][:, j], 95)[0], 'hi': interval(v[1][:, j], 95)[1]} for (n, k), r in RES.items() for m, v in r.items() for j, c in enumerate(COV + ([] if 'adjusted' in m else ['nikon']), 1)]
T3 = pd.DataFrame(rows); T3.to_csv(OUT/'r3_coefficients.csv', index=False); T3['cell'] = ['%.2f [%.2f, %.2f]' % x for x in zip(T3.pct, T3.lo, T3.hi)]
r = RES[('held-out', 'arteriolar_width')]
def gap(a, b_, res=r): x = res[a][1][:, 1] - res[b_][1][:, 1]; lo, hi = interval(x, 95); return res[a][0][1] - res[b_][0][1], lo, hi
d, lo, hi = gap('default AU', 'disc-calibrated AU'); h3a = 'inconclusive (too few low-resolution patients)' if n_low < 30 else 'supported' if lo > 0 else 'not supported'; print('\nH3a, default minus calibrated, arteriolar width: %.3f [%.3f, %.3f] -> %s' % (d, lo, hi, h3a))
d, lo, hi = gap('disc-calibrated AU', 'adjusted for image-size group'); h3b = 'inconclusive (too few low-resolution patients)' if n_low < 30 else {'works': 'agrees', 'fails': 'disagrees', 'inconclusive': 'inconclusive'}[label(lo, hi)]; print('H3b, calibrated minus size-adjusted: %.3f [%.3f, %.3f] -> %s' % (d, lo, hi, h3b))
for a in ('grid units (divided by image size)', 'common resolution', 'disc calibration of each image', 'default AU'): print('   %s minus size-adjusted: %.3f [%.3f, %.3f]' % (a, *gap(a, 'adjusted for image-size group')))
q = RES[('Paper 1 set', 'arteriolar_width')]; print('Paper 1 set (previously seen): default minus calibrated %.3f [%.3f, %.3f]; calibrated minus size-adjusted %.3f [%.3f, %.3f]' % (*gap('default AU', 'disc-calibrated AU', q), *gap('disc-calibrated AU', 'adjusted for image-size group', q)))
print('\nAge coefficient, % of mean width per decade [95% CI]:'); print(T3[T3.covariate == 'age10'].pivot(index='model', columns=['set', 'biomarker'], values='cell').fillna('').to_string())
print('\nOther coefficients, arteriolar width, % of mean width:'); print(T3[(T3.covariate != 'age10') & (T3.biomarker == 'arteriolar_width') & ~T3.model.str.contains('10%|R1')].pivot(index=['set', 'model'], columns='covariate', values='cell').fillna('').to_string())
c = HELD.complete.astype(bool); print('\nComplete and incomplete held-out cases:'); print(pd.DataFrame([{'cases': n, 'images': int(m.sum()), 'patients': HELD[m].patient_id.nunique(), 'age known': int(HELD[m].age.notna().sum()), 'mean age': HELD[m].age.mean(), 'female': HELD[m].female.mean(), **HELD[m].grp.value_counts().to_dict()} for n, m in (('complete', c), ('incomplete', ~c))]).fillna(0).to_string(index=False, float_format=lambda x: f'{x:.2f}'))
json.dump({'H4': {f'{x["size"]}_{x.method}': x['class'] for _, x in M.iterrows()}, 'H3a': h3a, 'H3b': h3b}, open(OUT/'summary.json', 'w'), indent=1); print('\nwritten', sorted(os.listdir(OUT)), '| minutes', round((time.time() - T0)/60, 1))
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.rstrip('\n').splitlines(True)}
CELLS = (C1, C2, C3, C4, C5, C6, C7, C8)
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd11: main analysis, R6, R4 and R3 (CPU)\n', 'Protocol Sections 7, 8, 10 and 12. Prints group results only.']}] + [code(c) for c in CELLS],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
if __name__ == '__main__': (ROOT/'notebooks'/'pd11_main_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
