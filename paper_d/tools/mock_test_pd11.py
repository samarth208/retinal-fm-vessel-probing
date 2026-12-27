"""Mock test of pd11 on invented inputs with planted effects; coefficients compared with direct least squares."""
import json, pathlib, shutil, sys, tempfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd11_main_analysis_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
M = pathlib.Path(tempfile.mkdtemp()); rng = np.random.default_rng(8); S880 = 880/2882
GR = {'Canon 2984x2304': (2882, 60, 12, .18, 0), 'Canon 2390x1880': (2428, 60, 12, .168, 0), 'Canon 951x874': (916, 23, 8, .141, 0), 'Nikon 2672x2056': (2492, 60, 12, .161, 1)}
AF = {'vessel_density': ('Vessel_density', .074, .01), 'fractal_dimension': ('Fractal_dimension', 1.49, .03), 'mean_width': ('Average_width', 4.97, .3), 'arteriolar_width': ('Artery_Average_width', 4.43, .33), 'venular_width': ('Vein_Average_width', 5.0, .35), 'crae': ('CRAE_Knudtson_zone_b', 6., .5), 'crve': ('CRVE_Knudtson_zone_b', 8., .6)}
SC = ('mean_width', 'arteriolar_width', 'venular_width', 'crae', 'crve')
def people(n, tag, start, p):
    g = rng.choice(list(GR), n, p=p); d = pd.DataFrame({'image_id': [f'{tag}{i:05d}' for i in range(n)], 'patient_id': start + rng.integers(0, int(.9*n), n), 'grp': g})
    ag = d.groupby('patient_id').grp.first(); a = pd.Series({q: np.clip(rng.normal(GR[x][1], GR[x][2]), 5, 95) for q, x in ag.items()}); d['grp'] = d.patient_id.map(ag); d['age'] = d.patient_id.map(a)
    for c, q in (('female', .6), ('diabetes', .2), ('any_dr', .1), ('hypertension', .3)): d[c] = d.patient_id.map(pd.Series({x: float(rng.random() < q) for x in ag.index}))
    d['nikon'] = [float(GR[x][4]) for x in d.grp]; d['camera'], d['size'] = d.grp.str.split().str[0], d.grp.str.split().str[1]; d['complete'] = rng.random(n) < .85; d.loc[~d.complete, 'age'] = np.nan; return d
def features(d):
    a = d.age.fillna(60).values; f = {}
    for k, (_, m, s) in AF.items(): f[k] = m*(1 - (.012*(a - 60)/10 if k in SC else 0)) + rng.normal(0, s, len(d))
    v = pd.DataFrame(f, index=d.image_id); v.loc[rng.random(len(d)) < .75, ['crae', 'crve']] = np.nan; v['crop'] = [GR[x][0] + 2*rng.integers(-3, 4) for x in d.grp]; return v
def write(kind, items, parts, scale_of, base, shift, noise, grade):
    n = len(items); fr, cr, qr = [], [], []
    for i, c in items:
        s = scale_of(i, c); b = base.loc[i]; crop = 2*round(b.crop*s/2); sr = 8*crop/912; nm = f'{i}__{c}.png'; r = {'Name': nm}
        for k, (col, m, sd) in AF.items(): v = b[k]*(1 + shift.get(c, 0)*(k in SC)) + (rng.normal(0, noise.get(c, 0)*sd) if noise.get(c) else 0); r[col] = v*(sr if k in SC else 1)
        fr.append(r); cr.append({'Name': nm, 'radius': crop/2, 'Scale_resolution': sr}); qr.append({'Name': nm, 'Prediction': grade(i, c)})
    for j in range(parts): p = M/f'{kind}{j}'/f'm3_seg_{kind}_{j}'; p.mkdir(parents=True); pd.DataFrame(fr[j::parts]).to_csv(p/'ALL_Macular_Features.csv', index=False); pd.DataFrame(qr[j::parts]).to_csv(p/'ALL_results_ensemble.csv', index=False)
    p = M/'s'/f'seg_{kind}'/'chunk00'/'M0'; p.mkdir(parents=True); pd.DataFrame(cr).to_csv(p/'crop_info.csv', index=False)
P = [.45, .25, .05, .25]; held, p1 = people(1300, 'h', 0, P), people(900, 'p', 100000, P); bh, bp = features(held), features(p1); base = pd.concat([bh, bp]); grp = pd.concat([held, p1]).set_index('image_id').grp; REF = 'Canon 2984x2304'
r6 = pd.concat([held.assign(set='heldout'), p1.assign(set='paper1')]); r6 = r6[(r6.grp == REF) & r6.complete]; rejects = set(held.image_id[:20]); shift, noise = {'s18': .10}, {'s880': .05, 's18': .3, 'common': .05}
write('orig', [(i, 'orig') for i in held.image_id], 3, lambda i, c: 1, base, shift, noise, lambda i, c: 2 if i in rejects else 0)
write('common', [(i, 'common') for i in held.image_id], 3, lambda i, c: min(1, 880/GR[grp[i]][0]), base, shift, noise, lambda i, c: 0)
write('r6', [(i, 's18') for i in r6[r6.set == 'heldout'].image_id] + [(i, c) for i in r6[r6.set == 'paper1'].image_id for c in ('s880', 's18')], 2, lambda i, c: {'s880': S880, 's18': .18}[c], base, shift, noise, lambda i, c: 2 if c == 's18' and i.endswith('7') else 0)
q = M/'s/seg_orig/chunk00/M2/optic_disc_cup/raw'; q.mkdir(parents=True); mask = {}
for g, v in GR.items(): im = Image.new('L', (400, 400)); z = v[3]*200; ImageDraw.Draw(im).ellipse([200 - z, 200 - z, 200 + z, 200 + z], fill=255); im.save(M/f'{g[:3]}{v[0]}.png'); mask[g] = (M/f'{g[:3]}{v[0]}.png').read_bytes()
for i in held.image_id: (q/f'{i}__orig.png').write_bytes(mask[grp[i]])
f = M/'z/pd01_outputs'; f.mkdir(parents=True); px = {g: .008*(GR[REF][3]*GR[REF][0])/(v[3]*v[0]) for g, v in GR.items()}
json.dump({'S880': S880, 'S18': .18, 'groups': [{'grp': g, 'crop': v[0], 'disc_px': v[3]*v[0], 'px_mm': px[g]} for g, v in GR.items()], 'margins': {k: {'lo': AF[k][1] - 6*AF[k][2], 'hi': AF[k][1] + 6*AF[k][2], 'm_rep': 1} for k in list(AF)[:5]}}, open(f/'freeze.json', 'w'))
held.to_csv(f/'heldout.csv', index=False); r6.to_csv(f/'r6_set.csv', index=False); p1.assign(crop=bp.crop.values, SR=8*bp.crop.values/912, disc_px=[GR[g][3]*GR[g][0] for g in p1.grp]).to_csv(f/'paper1_set.csv', index=False)
o = M/'y/pb02c_outputs'; o.mkdir(parents=True); pd.DataFrame({'Name': p1.image_id + '.png', **{v[0]: bp[k].values*(8*bp.crop.values/912 if k in SC else 1) for k, v in AF.items()}}).to_csv(o/'ALL_Macular_Features.csv', index=False)
t = M/'x/pd10_outputs'; t.mkdir(parents=True); json.dump({'disc_factor': {'s880': 1/S880, 's18': 1/.18}}, open(t/'r1_summary.json', 'w')); pd.DataFrame([{'cond': 's880', 'biomarker': k, 'change': .05} for k in list(AF)[:5]]).to_csv(t/'r1_main.csv', index=False)
ns = {}; REP = int(sys.argv[1]) if len(sys.argv) > 1 else 120
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('/kaggle/working/pd11_outputs', f'{M}/out').replace('B, MIX, MIX_POINT = 2000, 10, 1000', f'B, MIX, MIX_POINT = {REP}, 4, 60').replace('for _ in range(2000)', 'for _ in range(600)'); exec(c, ns)
D, S = ns['D_ALL'], ns['SETTINGS']; lst = np.linalg.lstsq
for seed, draw in ((3, np.arange(len(D.up))), (4, np.random.default_rng(1).integers(0, len(D.up), len(D.up)))):
    ref, out, info = ns['coefficients'](D, draw, np.random.default_rng(seed), 1, [(.10, 25)]); rows = np.concatenate([D.rows[i] for i in draw]); cnt = np.array([len(D.rows[i]) for i in draw]); unit = np.repeat(np.arange(len(draw)), cnt); s = np.bincount(unit, D.age[rows]); z = s/cnt
    u, got = ns['choose']((z - z.mean())/z.std(), cnt, s, .1*len(rows), 25, np.random.default_rng(seed)); m = np.isin(unit, u); X = D.X[rows]; assert abs(D.age[rows][~m].mean() - D.age[rows][m].mean() - got) < 1e-9
    r = D.r.iloc[rows]; F, G = ns['FULL'].loc[r.index], ns['FULL'].loc[r.index]
    for ti, (sz, k) in enumerate(ns['TARGETS']):
        L = ns['LOW'][sz].loc[r.index]; w = k in ns['WID']; gf, gl = F[k].values/(F.SR.values if w else 1), L[k].values/(L.SR.values if w else 1); ok = ~np.isnan(gf) & ~np.isnan(gl) & (gf > D_lo) & (gl > D_lo) if (D_lo := -1e9) else None
        ok &= (gf >= ns['LO'][k]) & (gf <= ns['HI'][k]) & (gl >= ns['LO'][k]) & (gl <= ns['HI'][k]); sf, sl = (F.SR.values, L.SR.values) if w else (1, 1); fac = ns['FACT'][sz] if w else 1; c = lambda y, Z=X: 100*lst(Z[ok], y[ok], rcond=None)[0][1]/y[ok].mean()
        want = [c(np.where(m, gl*sl, gf*sf)), c(np.where(m, gl*sl*fac, gf*sf)), c(np.where(m, gl, gf)), c(np.where(m, gl, gf), np.c_[X, m]), c(gl), c(np.where(m, gf*sl, gf*sf))]; assert np.allclose(out[0, 0, ti], want, rtol=1e-7), (sz, k, out[0, 0, ti], want); assert np.allclose(ref[ti], [c(gf*sf), c(gf)])
cl = ns['M'].set_index(['size', 'method']); assert cl.loc[('s880', 'a_default'), 'class'] == 'fails' and cl.loc[('s880', 'c_size_division'), 'class'] == 'works' and cl.loc[('s18', 'c_size_division'), 'class'] == 'fails' and abs(cl.loc[('s18', 'd_size_adjusted'), 'bias']) < .35, cl[['bias', 'class']]
r4 = ns['R4'].set_index(['size', 'share in one group', 'method']); assert r4.loc[('s880', 0, 'a_default'), 'false positives %'] < 8 and r4.loc[('s880', .5, 'a_default'), 'false positives %'] > 99 and r4.loc[('s880', .25, 'c_size_division'), 'false positives %'] < 9
A = ns['H']; g = A.g.arteriolar_width.values; ok = ~np.isnan(g); au = g*A.f.SR.values; c = lambda y, Z: 100*lst(Z[ok], y[ok], rcond=None)[0][1]/y[ok].mean(); res = ns['RES'][('held-out', 'arteriolar_width')]
assert np.isclose(res['default AU'][0][1], c(au, np.c_[A.base, A.cam])) and np.isclose(res['disc-calibrated AU'][0][1], c(au*A.px, np.c_[A.base, A.cam])) and np.isclose(res['adjusted for image-size group'][0][1], c(g, np.c_[A.base, A.dum]))
i = 5; dr = np.random.default_rng(11); draws = [dr.choice(A.up, len(A.up)) for _ in range(i + 1)][i]; rw = np.concatenate([np.where(A.i.patient_id.values == q)[0] for q in draws]); rw = rw[ok[rw]]; Z = np.c_[A.base, A.cam][rw]; assert np.isclose(res['default AU'][1][i, 1], 100*lst(Z, au[rw], rcond=None)[0][1]/au[rw].mean())
assert ns['h3a'] == 'supported' and abs(res['disc-calibrated AU'][0][1] - res['disc calibration of each image'][0][1]) < .5 and not set(rejects) & set(A.i.index)
print('MOCK TEST PASSED'); shutil.rmtree(M, ignore_errors=True)
