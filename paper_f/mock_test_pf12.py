"""Mock test of pf12a, pf12 and pf12c on invented data (no real data, no real file is read).
Checks: the Messidor-2 loader reproduces the invented person counts; ungradable photographs leave their examination out;
the three-dataset combination equals the clear-pair weighted mean of the per-dataset values; a strong shift shared by both eyes of
affected people gives C3 minus C2 above zero; the pooled file combines five datasets; the features script lists the photographs."""
import ast, json, pathlib, re, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
T = pathlib.Path(tempfile.mkdtemp())
for f in ('make_pf04.py', 'make_pf09.py', 'pf08_replication_features_gpu.py', 'make_pf12.py'): shutil.copy(H / f, T / f)
subprocess.run([sys.executable, str(T / 'make_pf12.py')], check=True)
code = lambda f: [''.join(c['source']) for c in json.load(open(T / f))['cells'] if c['cell_type'] == 'code']
M = T / 'input'; W = T / 'working'; W.mkdir()
rng = np.random.default_rng(7); D = 16; N = dict(clear=70, both=40, control=150, bad=5)
u = rng.normal(size=D); u /= np.linalg.norm(u); v = rng.normal(size=D); v /= np.linalg.norm(v)
pairs, grades, files, X = [], [], [], []
for i, kind in enumerate(sum(([k] * n for k, n in N.items()), [])):
    a = rng.normal(0, 0.7, D)
    gl, gr = {'clear': (2, 0), 'both': (1, 2), 'control': (0, 0), 'bad': (0, 0)}[kind]
    ext = '.png' if i % 2 else '.JPG'
    names = (f'IM{i:04d}_L{ext}', f'IM{i:04d}_R{ext}'); pairs.append(names)
    for j, (n, g) in enumerate(zip(names, (gl, gr))):
        grades.append((n.replace('.JPG', '.jpg'), g, 0, 0 if (kind == 'bad' and j == 1) else 1))
        files.append(n); X.append(a + rng.normal(0, 0.55, D) + 1.2 * u * (g > 0) + 1.0 * v * (kind in ('clear', 'both')))
(M / 'datasets' / 'm2').mkdir(parents=True)
pd.DataFrame(pairs, columns=['left', 'right ']).to_csv(M / 'datasets' / 'm2' / 'messidor-2.csv', sep=';', index=False)
pd.DataFrame(grades, columns=['image_id', 'adjudicated_dr_grade', 'adjudicated_dme', 'adjudicated_gradable']).to_csv(M / 'datasets' / 'm2' / 'messidor_data.csv', index=False)
fo = M / 'notebooks' / 'pf12a'; fo.mkdir(parents=True); X = np.array(X, np.float32)
for mdl, Xm in (('retfound', X), ('dinov2', X + rng.normal(0, .3, X.shape).astype(np.float32))):
    np.save(fo / f'messidor2_{mdl}_pf12.npy', Xm); pd.DataFrame({'file': files}).to_csv(fo / f'messidor2_{mdl}_pf12_rows.csv', index=False)
QUANT = ('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3')
def fake(names, base):
    z = {}
    for k, n in enumerate(names):
        for q in QUANT:
            z[f'{n}__{q}__pt'] = np.float64(base + k / 10 + QUANT.index(q) / 100); z[f'{n}__{q}__bt'] = z[f'{n}__{q}__pt'] + rng.normal(0, .02, 2000)
        z[f'{n}__weight'] = np.int64(100 + 50 * k); z[f'{n}__controls'] = np.int64(400 + k)
    return z
for d, f, names, base in (('pf09', 'pf09_primary_bootstrap.npz', ('odir', 'deepdrid'), .1), ('pf09b', 'pf09b_bootstrap.npz', ('brset', 'mbrset'), .05)):
    (M / 'notebooks' / d).mkdir(parents=True); np.savez(M / 'notebooks' / d / f, **fake(names, base))
EXP = (N['clear'], N['control'])
ns = {}
for c in code('pf12_messidor2_analysis_cpu.ipynb'):
    c = c.replace("'/kaggle/input'", repr(str(M))).replace("'/kaggle/working/", repr(str(W) + '/')[:-1])
    c = c.replace("EXPECTED = {'messidor2': (119, 447)}", f"EXPECTED = {{'messidor2': {EXP}}}")
    exec(c, ns)
R = pd.read_csv(W / 'pf12_outputs' / 'pf12_results.csv')
get = lambda a, d, q: R[(R.analysis == a) & (R.dataset == d) & (R.quantity == q)].estimate.iloc[0]
ok = []
ok.append(('counts', ns['GOT']['messidor2'] == EXP))
ok.append(('bad examinations left out', int(ns['IMG']['messidor2'].adequate.eq(False).sum()) == N['bad']))
Z = dict(np.load(M / 'notebooks' / 'pf09' / 'pf09_primary_bootstrap.npz'))
w = {'odir': 100, 'deepdrid': 150, 'messidor2': N['clear']}
pt = {'odir': float(Z['odir__main__pt']), 'deepdrid': float(Z['deepdrid__main__pt']), 'messidor2': get('replication primary (10 seeds)', 'messidor2', 'main')}
want = sum(w[n] * pt[n] for n in w) / sum(w.values())
ok.append(('three-dataset weighted mean', abs(get('replication primary (10 seeds)', 'combined new (three datasets)', 'main') - want) < 2e-4))
ok.append(('C3 minus C2 above zero with a shared shift', get('replication primary (10 seeds)', 'messidor2', 'C3-C2') > 0.05))
ok.append(('R3 and R5 reported', {'R3 DINOv2', 'R5 unweighted mean'} <= set(R.analysis)))
(M / 'notebooks' / 'pf12').mkdir(parents=True); shutil.copy(W / 'pf12_outputs' / 'pf12_primary_bootstrap.npz', M / 'notebooks' / 'pf12')
ns2 = {}
for c in code('pf12c_pooled_cpu.ipynb'): exec(c.replace("'/kaggle/input'", repr(str(M))).replace("'/kaggle/working/", repr(str(W) + '/')[:-1]), ns2)
P = pd.read_csv(W / 'pf12c_pooled.csv')
ok.append(('pooled over five datasets', P.dataset.iloc[0].count('+') == 4))
# features script: the file list block finds the invented photographs and the outputs are renamed
F = code('pf12a_messidor2_features_gpu.ipynb')[0]; ast.parse(F)
img = M / 'notebooks' / 'pf11' / 'messidor2' / 'IMAGES'; img.mkdir(parents=True)
for n in files[:6]: (img / n).write_bytes(b'x')
(img / 'readme.txt').write_text('x')
block = F[F.index('# Messidor-2 photographs'):F.index("print('torch'")]
nsf = {'glob': __import__('glob'), 'os': __import__('os'), 'pd': pd, 'INP': str(M)}; exec(block, nsf)
ok.append(('features file list', len(nsf['m2']) == 6 and set(nsf['sets']) == {'messidor2'}))
ok.append(('features output names', "_pf12.npy" in F and "_pf08.npy" not in F and 'N_PHOTOS = 1748' in F))
for name, good in ok: print(('PASS ' if good else 'FAIL ') + name)
print('ALL PASS' if all(g for _, g in ok) else 'SOME FAILED')
