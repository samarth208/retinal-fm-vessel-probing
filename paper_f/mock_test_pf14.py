"""Mock test of pf14 on invented data (no real data, no real file is read). Uses the pf09 mock data generator.
Checks: label counts equal the invented design; with nobody dropped the P1 machinery reproduces posted R1 exactly and the
P2 machinery reproduces the primary analysis exactly; P2's C1 equals a direct mean over the kept clear pairs; the rerun
primary equals pf09's own estimate."""
import ast, json, pathlib, tempfile, io, contextlib, shutil, subprocess, sys
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
_t = ast.parse((H / 'mock_test_pf09.py').read_text()); _ns = {}
exec(compile(ast.Module([n for n in _t.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name in ('make',))
                         or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('N',))], []), 'mock_test_pf09', 'exec'), _ns)
make, N = _ns['make'], _ns['N']
T = pathlib.Path(tempfile.mkdtemp())
for f in ('make_pf14.py',): shutil.copy(H / f, T / f)
subprocess.run([sys.executable, str(T / 'make_pf14.py')], check=True, capture_output=True)
code = lambda p: [''.join(c['source']) for c in json.load(open(p))['cells'] if c['cell_type'] == 'code']
P14 = code(T / 'pf14_odir_posthoc_cpu.ipynb')
M = T / 'input'; truth = make(M, 0.3, 1.0, 11)
cd = M / 'notebooks' / 'code' / 'pf09_code'; cd.mkdir(parents=True)
shutil.copy(H / 'pf09_replication_analysis_cpu.ipynb', cd / 'pf09_replication_analysis_cpu.ipynb'); (cd / 'make_pf09.py').write_text('# placeholder for the glob\n')
# invented keywords: laser in some unaffected eyes of clear pairs and in some control eyes; some controls not "normal fundus" only
xl = next(M.rglob('data.xlsx')); d = pd.read_excel(xl)
kinds = sum(([k] * n for k, n in N.items()), [])
las_cp = las_ct = nn_ct = r1 = 0
for i, kind in enumerate(kinds):
    if kind == 'clear':
        if i % 4 == 0: d.loc[i, 'Right-Diagnostic Keywords'] = 'laser spot'; las_cp += 1
        r1 += d.loc[i, 'Right-Diagnostic Keywords'] == 'normal fundus'
    if kind == 'control':
        if i % 5 == 0: d.loc[i, 'Right-Diagnostic Keywords'] = 'laser spot，normal fundus'; las_ct += 1; nn_ct += 1
        elif i % 7 == 0: d.loc[i, 'Left-Diagnostic Keywords'] = 'drusen'; nn_ct += 1
d.to_excel(xl, index=False)
EXP = (truth['odir'][0], truth['odir'][1], int(r1))
def run(mode, boot=300):
    ns = {'__name__': '__main__'}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in P14:
            c = c.replace("INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'", f"INP_ROOT = {str(M)!r}; WORK = {str(T / 'w')!r}")
            c = c.replace("MODE = 'counts'", f"MODE = {mode!r}").replace('(437, 2366, 250)', repr(EXP))
            c = c.replace("for c in cells[:3]:", "for c in [x.replace('SEED, K, BOOT, MASK = 2027, 5, 2000, 10', 'SEED, K, BOOT, MASK = 2027, 5, %d, 10' % BOOTN).replace('SEEDS = (2027, 1, 2, 3, 4, 5, 6, 7, 8, 9)', 'SEEDS = (2027, 1, 2)').replace('N_JOBS = 4', 'N_JOBS = 1') for x in cells[:3]]:")
            ns['BOOTN'] = boot; exec(c, ns)
    return buf.getvalue(), ns
fails = []
def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name)
    if not ok: fails.append(name)
out, ns = run('counts'); C = ns['COUNTS']
check(f'counts: clear {C["clear"]} control {C["control"]} R1 {C["p1_clear"]} == {EXP}', (C['clear'], C['control'], C['p1_clear']) == EXP)
check(f'counts: controls both normal {C["p1_control"]} == {truth["odir"][1] - nn_ct}', C['p1_control'] == truth['odir'][1] - nn_ct)
check(f'counts: P2 clear {C["p2_clear"]} == {EXP[0] - las_cp}, control {C["p2_control"]} == {EXP[1] - las_ct}', C['p2_clear'] == EXP[0] - las_cp and C['p2_control'] == EXP[1] - las_ct)
check('counts mode computed no score', 'RUNS' not in ns and 'odir RETFound' not in out)
out, ns = run('full'); print(out[-1500:])
MAT, es, ess, A, B = ns['MAT'], ns['estimate_seeds'], ns['estimate_subset'], ns['ALL_CP'], ns['ALL_CT']
r1p = es(MAT, focus=ns['R1_CP']); r1s = ess(MAT, A, B, focus=ns['R1_CP'])
check('P1 machinery with all controls kept equals posted R1', all(abs(r1p[0][q] - r1s[0][q]) < 1e-12 and np.allclose(r1p[1][q], r1s[1][q], equal_nan=True) for q in ns['QUANT']))
pr, ps = es(MAT), ess(MAT, A, B)
check('P2 machinery with nobody dropped equals the primary', all(abs(pr[0][q] - ps[0][q]) < 1e-12 and np.allclose(pr[1][q], ps[1][q], equal_nan=True) for q in ns['QUANT']))
p2 = ess(MAT, ~ns['LAS_CP'], ~ns['LAS_CT'])
direct = np.mean([m['w'][~ns['LAS_CP']].mean() for m in MAT])
check(f'P2 C1 {p2[0]["C1"]:.6f} equals direct mean over kept clear pairs {direct:.6f}', abs(p2[0]['C1'] - direct) < 1e-12)
R = pd.read_csv(T / 'w' / 'pf14_outputs' / 'pf14_results.csv')
check('results file has rerun primary, P1 and P2', R.analysis.str.startswith(('replication primary', 'P1 post hoc', 'P2 post hoc')).groupby(R.analysis).any().all() and R.analysis.nunique() == 3)
print('\nALL PASS' if not fails else f'\n{len(fails)} FAILED: {fails}')
