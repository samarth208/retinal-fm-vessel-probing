"""Mock test of pf13 and pf13c on invented data (no real data, no real file is read).
Checks: cells 3 and 4 equal the posted pf10 cells; cell 1 runs the posted pf12 loader and reproduces the invented person counts;
cell 2 finds every Messidor-2 photograph, whatever the letter case of its name, and keeps both eyes of a person in one fold;
pf13c equals the clear-pair weighted mean of three datasets. The training cells are the pf10 cells, tested by mock_test_pf10."""
import json, pathlib, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
T = pathlib.Path(tempfile.mkdtemp())
for f in ('make_pf04.py', 'make_pf09.py', 'make_pf10.py', 'make_pf12.py', 'pf08_replication_features_gpu.py', 'make_pf13.py'): shutil.copy(H / f, T / f)
for m in ('make_pf10.py', 'make_pf12.py', 'make_pf13.py'): subprocess.run([sys.executable, str(T / m)], check=True, capture_output=True)
code = lambda f: [''.join(c['source']) for c in json.load(open(T / f))['cells'] if c['cell_type'] == 'code']
M = T / 'input'; W = T / 'working'; W.mkdir()
code_dir = M / 'notebooks' / 'pf12code' / 'pf12_code'; code_dir.mkdir(parents=True)
for f in ('make_pf12.py', 'pf12_messidor2_analysis_cpu.ipynb'): shutil.copy(T / f, code_dir / f)
rng = np.random.default_rng(3); N = dict(clear=40, both=20, control=60, bad=3)
pairs, grades, files = [], [], []
for i, kind in enumerate(sum(([k] * n for k, n in N.items()), [])):
    gl, gr = {'clear': (2, 0), 'both': (1, 2), 'control': (0, 0), 'bad': (0, 0)}[kind]
    ext = '.png' if i % 2 else '.JPG'
    names = (f'IM{i:04d}_L{ext}', f'IM{i:04d}_R{ext}'); pairs.append(names)
    for j, (n, g) in enumerate(zip(names, (gl, gr))):
        grades.append((n.replace('.JPG', '.jpg'), g, 0, 0 if (kind == 'bad' and j == 1) else 1)); files.append(n)
d = M / 'datasets' / 'm2'; d.mkdir(parents=True)
pd.DataFrame(pairs, columns=['left', 'right ']).to_csv(d / 'messidor-2.csv', sep=';', index=False)
pd.DataFrame(grades, columns=['image_id', 'adjudicated_dr_grade', 'adjudicated_dme', 'adjudicated_gradable']).to_csv(d / 'messidor_data.csv', index=False)
fo = M / 'notebooks' / 'pf12a'; fo.mkdir(parents=True)
for mdl in ('retfound', 'dinov2'):
    np.save(fo / f'messidor2_{mdl}_pf12.npy', rng.normal(size=(len(files), 8)).astype(np.float32)); pd.DataFrame({'file': files}).to_csv(fo / f'messidor2_{mdl}_pf12_rows.csv', index=False)
(M / 'notebooks' / 'pf09').mkdir(parents=True); np.savez(M / 'notebooks' / 'pf09' / 'pf09_primary_bootstrap.npz', x=np.zeros(1))
img = M / 'notebooks' / 'pf11' / 'messidor2' / 'IMAGES'; img.mkdir(parents=True)
for n in files: (img / n).write_bytes(b'x')
ok = []
C, P10 = code('pf13_finetune_messidor2_gpu.ipynb'), code('pf10_finetune_gpu.ipynb')
ok.append(('training cells equal pf10', C[2] == P10[2] and C[3] == P10[3]))
ns = {}
for c in C[:2]: exec(c.replace("INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'", f"INP_ROOT = {str(M)!r}; WORK = {str(W)!r}"), ns)
p, x = ns['p'], ns['x']
ok.append(('counts', (int((p.type == 'clear').sum()), int((p.type == 'control').sum())) == (N['clear'], N['control'])))
ok.append(('all photographs found', bool(x.path.notna().all()) and len(x) == len(files) - N['bad']))
ok.append(('one fold per person', bool((x.groupby('person').fold.nunique() == 1).all())))
Z = {}
for n, w, base in (('odir', 437, .11), ('deepdrid', 131, .37), ('messidor2', 119, .16)):
    z = {f'{n}__{q}__pt': np.float64(base + k / 100) for k, q in enumerate(('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3'))}
    z.update({f'{n}__{q}__bt': z[f'{n}__{q}__pt'] + rng.normal(0, .02, 2000) for q in ('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3')})
    z.update({f'{n}__weight': np.int64(w), f'{n}__controls': np.int64(100)})
    (M / 'notebooks' / f'pf10{n}').mkdir(parents=True, exist_ok=True); np.savez(M / 'notebooks' / f'pf10{n}' / f'pf10_{n}_bootstrap.npz', **z); Z[n] = (base, w)
ns2 = {}
exec(code('pf13c_combine_cpu.ipynb')[0].replace("'/kaggle/input'", repr(str(M))).replace("'/kaggle/working/", repr(str(W) + '/')[:-1]), ns2)
R = pd.read_csv(W / 'pf13c_combined.csv'); got = R[R.quantity == 'main'].estimate.iloc[0]
want = sum(b * w for b, w in Z.values()) / sum(w for _, w in Z.values())
ok.append(('three-dataset weighted mean', abs(got - want) < 2e-4 and R.dataset.iloc[0] == 'combined new (three datasets)'))
for name, good in ok: print(('PASS ' if good else 'FAIL ') + name)
print('ALL PASS' if all(g for _, g in ok) else 'SOME FAILED')
