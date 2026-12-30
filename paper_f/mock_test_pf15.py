"""Mock test of pf15a and pf15b on invented data (no real data, no real file is read). Uses the pf09 mock generator for ODIR-5K and
DeepDRiD and a Messidor-2 generator as in mock_test_pf12. Checks: counts mode reads no feature and computes no score; planted
identical files across patient IDs and within one patient are found; a planted near-identical feature pair is found; with nobody
dropped the P3 and P4 machinery reproduces the primary analysis exactly; P3 and P4 C1 equal direct means over the kept clear pairs;
cohort counts equal the invented design; the AUROC point equals an independent per-fold computation; results files are complete."""
import ast, json, pathlib, tempfile, io, contextlib, shutil, subprocess, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
H = pathlib.Path(__file__).resolve().parent
_t = ast.parse((H / 'mock_test_pf09.py').read_text()); _ns = {}
exec(compile(ast.Module([n for n in _t.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name in ('make',))
                         or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('N',))], []), 'mock_test_pf09', 'exec'), _ns)
make, N = _ns['make'], _ns['N']
T = pathlib.Path(tempfile.mkdtemp())
for f in ('make_pf15.py', 'make_pf04.py', 'make_pf09.py', 'make_pf12.py', 'pf08_replication_features_gpu.py'): shutil.copy(H / f, T / f)
subprocess.run([sys.executable, str(T / 'make_pf15.py')], check=True, capture_output=True)
subprocess.run([sys.executable, str(T / 'make_pf12.py')], check=True, capture_output=True)
code = lambda p: [''.join(c['source']) for c in json.load(open(p))['cells'] if c['cell_type'] == 'code']
fails = []
def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name)
    if not ok: fails.append(name)
SMALL = lambda x: x.replace('SEED, K, BOOT, MASK = 2027, 5, 2000, 10', 'SEED, K, BOOT, MASK = 2027, 5, 300, 10').replace(
    'SEEDS = (2027, 1, 2, 3, 4, 5, 6, 7, 8, 9)', 'SEEDS = (2027, 1, 2)').replace('N_JOBS = 4', 'N_JOBS = 1')
def run(cells, M, W, mode, subs):
    ns = {'__name__': '__main__'}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            c = c.replace("INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'", f"INP_ROOT = {str(M)!r}; WORK = {str(W)!r}")
            c = c.replace("MODE = 'counts'", f"MODE = {mode!r}")
            c = c.replace("    for c in cs: exec(c.replace(", "    for c in [SMALL(x) for x in cs]: exec(c.replace(")
            for a, b in subs: c = c.replace(a, b)
            ns['SMALL'] = SMALL; exec(c, ns)
    return buf.getvalue(), ns
def auc_direct(runs):
    vals = []
    for r in runs:
        e = r['e'].copy(); e['score'] = [r['es'][(q, i)] for q, i in zip(e.person, e.eye)]; e['fold'] = e.person.map(r['fold'])
        vals.append(np.mean([roc_auc_score(g.grade > 0, g.score) for _, g in e.groupby('fold') if (g.grade > 0).nunique() == 2]))
    return float(np.mean(vals))

# ---------- pf15a: ODIR-5K audit, P3, P6 ----------
M = T / 'input_a'; Wa = T / 'w_a'; truth = make(M, 0.3, 1.0, 11)
cd = M / 'notebooks' / 'code' / 'pf09_code'; cd.mkdir(parents=True); shutil.copy(H / 'pf09_replication_analysis_cpu.ipynb', cd / 'pf09_replication_analysis_cpu.ipynb')
d = pd.read_excel(next(M.rglob('data.xlsx'))); kinds = sum(([k] * n for k, n in N.items()), [])
img = M / 'datasets' / 'andrewmvd' / 'odir' / 'ODIR-5K' / 'Training Images'; img.mkdir(parents=True)
for i in d.ID:
    for side in ('left', 'right'): (img / f'{i}_{side}.jpg').write_bytes(f'photo {i} {side}'.encode())
ctl = [i for i, k in enumerate(kinds) if k == 'control']; clr = [i for i, k in enumerate(kinds) if k == 'clear']; both = [i for i, k in enumerate(kinds) if k == 'both']
(img / f'{ctl[1]}_left.jpg').write_bytes((img / f'{ctl[0]}_left.jpg').read_bytes())          # identical files across two control people
(img / f'{clr[0]}_right.jpg').write_bytes((img / f'{ctl[2]}_right.jpg').read_bytes())         # a clear pair's unaffected eye equals a control eye
(img / f'{both[0]}_right.jpg').write_bytes((img / f'{both[0]}_left.jpg').read_bytes())        # left and right identical within one person
EXACT = sorted({f'o{ctl[0]}', f'o{ctl[1]}', f'o{clr[0]}', f'o{ctl[2]}'})
fo = next(M.rglob('odir_retfound_pf08.npy')); X = np.load(fo); rows = pd.read_csv(str(fo).replace('.npy', '_rows.csv')).file.tolist()
X[rows.index(f'{ctl[5]}_left.jpg')] = X[rows.index(f'{clr[3]}_left.jpg')]; np.save(fo, X)   # near-identical features only
NEARP = {f'o{ctl[5]}', f'o{clr[3]}'}
exp = (truth['odir'][0], truth['odir'][1])
subs = [('(437, 2366)', repr(exp))]
A = code(T / 'pf15a_odir_audit_cpu.ipynb')
out, ns = run(A, M, Wa, 'counts', subs); C = ns['COUNTS']
check('pf15a counts: no feature read, no score', 'RO' not in ns and 'FO' not in ns and 'RETFound' not in out)
check(f'pf15a exact duplicates across IDs: {ns["EXACT_PEOPLE"]} == {EXACT}', ns['EXACT_PEOPLE'] == EXACT)
check(f'pf15a within-person identical groups {C["within_person_groups"]} == 1', C['within_person_groups'] == 1)
check('pf15a names, IDs and files all match', C['name_mismatch'] == 0 and C['missing_files'] == 0 and C['distinct_ids'] == len(d))
out, ns = run(A, M, Wa, 'full', subs); print(out[-1200:])
check(f'pf15a near-identical people found {sorted(NEARP)}', NEARP <= set(ns['NEAR_PEOPLE']))
MO, es, ess = ns['MO'], ns['estimate_seeds'], ns['estimate_subset']
a1, a2 = np.ones(MO[0]['n'], bool), np.ones(MO[0]['nc'], bool)
pr, ps = es(MO), ess(MO, a1, a2)
check('pf15a P3 machinery with nobody dropped equals the primary', all(abs(pr[0][q] - ps[0][q]) < 1e-12 and np.allclose(pr[1][q], ps[1][q], equal_nan=True) for q in ns['QUANT']))
kc = ~np.isin(ns['cp0'], ns['DUP_PEOPLE']); p3 = ess(MO, kc, ~np.isin(ns['ct0'], ns['DUP_PEOPLE']))
direct = np.mean([m['w'][kc].mean() for m in MO])
check(f'pf15a P3 C1 {p3[0]["C1"]:.6f} equals direct mean {direct:.6f}', abs(p3[0]['C1'] - direct) < 1e-12)
AU = pd.read_csv(Wa / 'pf15a_outputs' / 'pf15a_auroc.csv').set_index('dataset')
for nm, runs in (('odir', ns['RO']), ('deepdrid', ns['RD'])):
    dv = auc_direct(runs); check(f'pf15a {nm} AUROC {AU.estimate[nm]:.4f} equals direct {dv:.4f}, inside its interval', abs(AU.estimate[nm] - round(dv, 4)) < 1e-9 and AU.ci_low[nm] <= dv <= AU.ci_high[nm])
R = pd.read_csv(Wa / 'pf15a_outputs' / 'pf15a_results.csv')
check('pf15a results: odir and deepdrid reruns and P3', set(R.analysis) == {'replication primary (10 seeds), rerun', 'P3 post hoc: people sharing a photograph with another person left out'} and set(R.dataset) == {'odir', 'deepdrid'})

# ---------- pf15b: Messidor-2 cohorts P4, P5, P6 ----------
M = T / 'input_b'; Wb = T / 'w_b'; rng = np.random.default_rng(7); D = 16; NM = dict(clear=70, both=40, control=150, bad=5)
u = rng.normal(size=D); u /= np.linalg.norm(u); v = rng.normal(size=D); v /= np.linalg.norm(v)
pairs, grades, files, X, cohort = [], [], [], [], []
for i, kind in enumerate(sum(([k] * n for k, n in NM.items()), [])):
    a = rng.normal(0, 0.7, D); gl, gr = {'clear': (2, 0), 'both': (1, 2), 'control': (0, 0), 'bad': (0, 0)}[kind]
    e = '.png' if i % 3 else '.JPG'; names = (f'IM{i:04d}_L{e}', f'IM{i:04d}_R{e}'); pairs.append(names); cohort.append((kind, e == '.JPG'))
    for j, (n, g) in enumerate(zip(names, (gl, gr))):
        grades.append((n.replace('.JPG', '.jpg'), g, 0, 0 if (kind == 'bad' and j == 1) else 1)); files.append(n)
        X.append(a + rng.normal(0, 0.55, D) + 1.2 * u * (g > 0) + 1.0 * v * (kind in ('clear', 'both')) + 0.8 * v * (e == '.JPG') * (kind == 'control'))
(M / 'datasets' / 'm2').mkdir(parents=True)
pd.DataFrame(pairs, columns=['left', 'right ']).to_csv(M / 'datasets' / 'm2' / 'messidor-2.csv', sep=';', index=False)
pd.DataFrame(grades, columns=['image_id', 'adjudicated_dr_grade', 'adjudicated_dme', 'adjudicated_gradable']).to_csv(M / 'datasets' / 'm2' / 'messidor_data.csv', index=False)
fo = M / 'notebooks' / 'pf12a'; fo.mkdir(parents=True); X = np.array(X, np.float32)
for mdl, Xm in (('retfound', X), ('dinov2', X + rng.normal(0, .3, X.shape).astype(np.float32))):
    np.save(fo / f'messidor2_{mdl}_pf12.npy', Xm); pd.DataFrame({'file': files}).to_csv(fo / f'messidor2_{mdl}_pf12_rows.csv', index=False)
(M / 'notebooks' / 'pf09').mkdir(parents=True); np.savez(M / 'notebooks' / 'pf09' / 'pf09_primary_bootstrap.npz', x=np.zeros(1))
cd = M / 'notebooks' / 'code' / 'pf12_code'; cd.mkdir(parents=True); shutil.copy(T / 'pf12_messidor2_analysis_cpu.ipynb', cd / 'pf12_messidor2_analysis_cpu.ipynb')
EXT = (sum(1 for k, x in cohort if k == 'clear' and x), sum(1 for k, x in cohort if k == 'control' and x))
ORI = (sum(1 for k, x in cohort if k == 'clear' and not x), sum(1 for k, x in cohort if k == 'control' and not x))
B = code(T / 'pf15b_messidor2_cohorts_cpu.ipynb'); subs = [('(119, 447)', repr((NM['clear'], NM['control'])))]
check('pf15b built from the posted pf12 notebook (same SHA-256)', __import__('hashlib').sha256((cd / 'pf12_messidor2_analysis_cpu.ipynb').read_bytes()).hexdigest().startswith('0204a1bd3da9414a'))
out, ns = run(B, M, Wb, 'counts', subs); C = ns['COUNTS']
check('pf15b counts: no feature read, no score', 'RM' not in ns and 'FM' not in ns)
check(f'pf15b Extension {C["extension_clear"], C["extension_control"]} == {EXT}, Original {C["original_clear"], C["original_control"]} == {ORI}, mixed 0',
      (C['extension_clear'], C['extension_control']) == EXT and (C['original_clear'], C['original_control']) == ORI and C['mixed_exams'] == 0)
out, ns = run(B, M, Wb, 'full', subs); print(out[-1500:])
MM, es, ess = ns['MM'], ns['estimate_seeds'], ns['estimate_subset']
a1, a2 = np.ones(MM[0]['n'], bool), np.ones(MM[0]['nc'], bool)
pr, ps = es(MM), ess(MM, a1, a2)
check('pf15b P4 machinery with nobody dropped equals the primary', all(abs(pr[0][q] - ps[0][q]) < 1e-12 and np.allclose(pr[1][q], ps[1][q], equal_nan=True) for q in ns['QUANT']))
p4 = ess(MM, ns['EXT_CP'], ns['EXT_CT']); direct = np.mean([m['w'][ns['EXT_CP']].mean() for m in MM])
check(f'pf15b P4 C1 {p4[0]["C1"]:.6f} equals direct mean over Extension clear pairs {direct:.6f}', abs(p4[0]['C1'] - direct) < 1e-12)
R = pd.read_csv(Wb / 'pf15b_outputs' / 'pf15b_results.csv')
check('pf15b results: rerun, P4, P5 and their difference', R.analysis.nunique() == 4)
dmain = R[(R.analysis.str.startswith('P4 minus')) & (R.quantity == 'main')].estimate.iloc[0]
e4 = R[(R.analysis.str.startswith('P4 post')) & (R.quantity == 'main')].estimate.iloc[0]; e5 = R[(R.analysis.str.startswith('P5')) & (R.quantity == 'main')].estimate.iloc[0]
check(f'pf15b difference {dmain} equals P4 minus P5 {e4 - e5:.4f}', abs(dmain - (e4 - e5)) <= 2e-4)
AU = pd.read_csv(Wb / 'pf15b_outputs' / 'pf15b_auroc.csv').set_index('dataset'); dv = auc_direct(ns['RM'])
check(f'pf15b AUROC {AU.estimate["messidor2"]:.4f} equals direct {dv:.4f}', abs(AU.estimate['messidor2'] - round(dv, 4)) < 1e-9)
out, ns = run(B, M, Wb, 'full', subs + [('MIN_PAIRS = 20', 'MIN_PAIRS = 1000')])
check('pf15b cohorts below the minimum are not estimated', 'not estimated: fewer than 1000' in out and not any(r['analysis'].startswith('P4') for r in ns['ROWS']))
print('\nALL PASS' if not fails else f'\n{len(fails)} FAILED: {fails}')
