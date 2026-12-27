"""Mock test of pd10 on invented inputs with known changes; statistics compared with direct calculations."""
import json, pathlib, shutil, tempfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd10_r1_analysis_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
M = pathlib.Path(tempfile.mkdtemp()); rng = np.random.default_rng(5); n = 300; ids = [f'img{i:05d}' for i in range(n)]
pid = np.r_[np.arange(283), np.arange(17)]; scale = {'c100': 1., 's50': .5, 's880': .305344, 's25': .25, 's18': .18}; rad = 1441 + rng.normal(0, 3, n)
C = {'Vessel_density': (.08, .012, .001492), 'Fractal_dimension': (1.5, .04, .00403), 'Average_width': (5., .4, .059), 'Artery_Average_width': (4.6, .4, .058), 'Vein_Average_width': (5.1, .4, .0647)}
name = ['vessel_density', 'fractal_dimension', 'mean_width', 'arteriolar_width', 'venular_width']
shift = {'c100': 0, 's50': .1, 's880': .2, 's25': 3, 's18': 6}; disc = {'c100': .18, 's50': .18, 's880': .18, 's25': .18, 's18': .16}
f = M/'a/pd01_outputs'; f.mkdir(parents=True); pd.DataFrame({'image_id': ids, 'patient_id': pid}).to_csv(f/'r1_sample.csv', index=False)
pd.DataFrame({'image_id': ids, 'SR': 8*2*rad/912}).to_csv(f/'paper1_set.csv', index=False)
json.dump({'S880': .305344, 'S18': .18, 'margins': {k: {'m_rep': v[2], 'lo': v[0] - 9*v[1], 'hi': v[0] + 9*v[1]} for k, v in zip(name, C.values())}}, open(f/'freeze.json', 'w'))
val = {c: rng.normal(v[0], v[1], n) for c, v in C.items()}; true = {}; rows = [[], []]
for q in range(15):
    k = range(q*20, q*20 + 20); d = M/f'b/pd02_outputs/chunk{q:02d}'; (d/'M0').mkdir(parents=True); (d/'M2/optic_disc_cup/raw').mkdir(parents=True); cr = []
    for i in k:
        for c, s in scale.items():
            nm = f'{ids[i]}__{c}.png'; sr = 8*2*rad[i]*s/912; cr.append({'Name': nm, 'radius': rad[i]*s, 'Scale_resolution': sr}); r = {'Name': nm}
            for a, v in C.items(): x = val[a][i] - shift[c]*v[2] + (rng.normal(0, v[2]) if c != 'c100' else 0); true[(ids[i], c, a)] = x; r[a] = x*(sr if 'width' in a else 1)
            if not (i == 180 and c == 's18'): rows[q % 2].append(r)
            im = Image.new('L', (800, 800)); z = disc[c]*400; ImageDraw.Draw(im).ellipse([400 - z, 400 - z, 400 + z, 400 + z], fill=255); im.save(d/'M2/optic_disc_cup/raw'/nm)
    pd.DataFrame(cr).to_csv(d/'M0/crop_info.csv', index=False)
for j in (0, 1): p = M/f'c{j}/m3_pd02_outputs_{j}'; p.mkdir(parents=True); pd.DataFrame(rows[j]).to_csv(p/'ALL_Macular_Features.csv', index=False)
p = M/'e/pb02c_outputs'; p.mkdir(parents=True); pd.DataFrame({'Name': [i + '.png' for i in ids], **{a: val[a]*(8*2*rad/912 if 'width' in a else 1) for a in C}}).to_csv(p/'ALL_Macular_Features.csv', index=False)
ns = {}
for c in cells: exec(c.replace("INP = '/kaggle/input'", f"INP = '{M}'").replace('/kaggle/working/pd10_outputs', f'{M}/out'), ns)
T = ns['T'].set_index(['cond', 'biomarker']); assert ns['H'] == {'H1': True, 'H2': True} and (T.loc['s18', 'class'] == 'sensitive').all() and (T.loc['s880', 'class'] == 'robust').all()
def direct(cond, a):
    ok = [i for i in range(n) if not (i == 180 and cond == 's18')]; x = np.array([true[(ids[i], 'c100', a)] for i in ok]); y = np.array([true[(ids[i], cond, a)] for i in ok]); g = pid[ok]; Y = np.c_[x, y]; N = len(x)
    gm = Y.mean(); msr = 2*((Y.mean(1) - gm)**2).sum()/(N - 1); msc = N*((Y.mean(0) - gm)**2).sum(); mse = ((Y - Y.mean(1, keepdims=True) - Y.mean(0) + gm)**2).sum()/(N - 1); icc = (msr - mse)/(msr + mse + 2*(msc - mse)/N)
    d = y - x; u = np.unique(g); mi = np.array([(g == q).sum() for q in u]); mb = np.array([d[g == q].mean() for q in u]); msb = (mi*(mb - d.mean())**2).sum()/(len(u) - 1); msw = sum(((d[g == q] - d[g == q].mean())**2).sum() for q in u)/(N - len(u))
    m0 = (N**2 - (mi**2).sum())/((len(u) - 1)*N); sd = np.sqrt(max((msb - msw)/m0, 0) + msw); return d.mean(), icc, d.mean() - 1.96*sd, d.mean() + 1.96*sd, N
for c in ('s50', 's18'):
    for k, a in zip(name, C): r = T.loc[(c, k)]; assert np.allclose([r.change, r.icc, r.loa_lo, r.loa_hi, r.n], direct(c, a), rtol=1e-8), (c, k)
rg = np.random.default_rng(11); d = np.array([true[(i, 's50', 'Average_width')] - true[(i, 'c100', 'Average_width')] for i in ids]); up = np.unique(pid)
bm = [np.concatenate([d[pid == p] for p in rg.choice(up, len(up))]).mean() for _ in range(2000)]; assert np.allclose(T.loc[('s50', 'mean_width'), ['lo', 'hi']].astype(float), np.percentile(bm, [2.5, 97.5]))
D = ns['DISC'].set_index('cond'); assert abs(D.loc['s880', 'disc_factor'] - 1/.305344) < .03 and not D.loc['s880', 'more_than_5%'] and D.loc['s18', 'more_than_5%'] and abs(D.loc['s18', 'disc_factor'] - .18/.16/.18) < .08
assert np.allclose(ns['V'].change, 0, atol=1e-9) and np.allclose(ns['V'].icc, 1)
print('MOCK TEST PASSED'); shutil.rmtree(M, ignore_errors=True)
