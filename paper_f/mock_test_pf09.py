"""Mock test of pf09, pf09b and pf09c on invented data with known structure (no real data, no real file is read).
Scenario A: a person's two eyes share most of their feature variation, no person-level shift: C2 minus C1 negative, C3 minus C2 near zero.
Scenario B: a strong shift shared by both eyes of affected people: C3 minus C2 positive.
Also checks: person counts from the loaders equal the invented design; joblib path gives the same numbers as the serial path;
the seed-averaged estimate equals the mean of single-seed estimates; pooled file combines four datasets."""
import json, pathlib, tempfile, io, contextlib, sys, time
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
import ast, types
_t = ast.parse((H / 'mock_test_pf04.py').read_text())  # reuse only its data generator make(), without running its tests
m04 = types.SimpleNamespace(); _ns = {}
exec(compile(ast.Module([n for n in _t.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name == 'make')], []), 'mock_test_pf04', 'exec'), _ns)
m04.make = _ns['make']
code = lambda f: [''.join(c['source']) for c in json.load(open(H / f))['cells'] if c['cell_type'] == 'code']
N = dict(clear=150, both=80, control=300, bad=40)

def make(M, rho, g, seed, ddr_scale=1):
    rng = np.random.default_rng(seed); D = 16
    u = rng.normal(size=D); u /= np.linalg.norm(u); v = rng.normal(size=D); v /= np.linalg.norm(v)
    def x_of(a, gr, kind): return a + rng.normal(0, np.sqrt(1 - rho), D) + 1.2 * u * (gr > 0) + g * v * (kind in ('clear', 'both'))
    # ODIR-5K: one photograph per eye, keywords
    kinds = sum(([k] * n for k, n in N.items()), [])
    kw = {0: 'normal fundus', 2: 'moderate non proliferative retinopathy', 1: 'mild nonproliferative retinopathy'}
    rows, X, files = [], [], []
    for i, kind in enumerate(kinds):
        a = rng.normal(0, np.sqrt(rho), D)
        gl, gr = {'clear': (2, 0), 'both': (2, 1), 'control': (0, 0), 'bad': (2, 0)}[kind]
        kl, kr = kw[gl], (kw[gr] if not (kind == 'clear' and i % 3 == 0) else 'cataract')
        if kind == 'bad': kr = 'low image quality'
        rows.append({'ID': i, 'Patient Age': 40 + i % 40, 'Patient Sex': ['Male', 'Female'][i % 2], 'Left-Fundus': f'{i}_left.jpg', 'Right-Fundus': f'{i}_right.jpg',
                     'Left-Diagnostic Keywords': kl, 'Right-Diagnostic Keywords': kr})
        for side, gg in (('left', gl), ('right', gr)): files.append(f'{i}_{side}.jpg'); X.append(x_of(a, gg, kind))
    od = M / 'datasets' / 'andrewmvd' / 'odir'; od.mkdir(parents=True); pd.DataFrame(rows).to_excel(od / 'data.xlsx', index=False)
    fo = M / 'notebooks' / 's' / 'pf08'; fo.mkdir(parents=True)
    X = np.array(X, np.float32)
    for mdl, Xm in (('retfound', X), ('dinov2', X + rng.normal(0, .3, X.shape).astype(np.float32))):
        np.save(fo / f'odir_{mdl}_pf08.npy', Xm); pd.DataFrame({'file': files}).to_csv(fo / f'odir_{mdl}_pf08_rows.csv', index=False)
    # DeepDRiD: two photographs per eye; per-eye grade; quality; training, validation and evaluation parts
    dd = M / 'notebooks' / 's' / 'pf08a' / 'deepdrid' / 'regular_fundus_images'; dd.mkdir(parents=True)
    dk = sum(([k] * (n * ddr_scale // 3) for k, n in (('clear', 130), ('both', 90), ('control', 160))), [])
    rng.shuffle(dk)
    files, X = [], []
    parts = {'training': [], 'validation': [], 'evaluation': []}
    for i, kind in enumerate(dk):
        part = ('training', 'validation', 'evaluation')[i % 3]; pid = 100 + i // 3
        a = rng.normal(0, np.sqrt(rho), D)
        gl, gr = {'clear': (3, 0), 'both': (2, 1), 'control': (0, 0)}[kind]
        for side, gg in (('l', gl), ('r', gr)):
            for k in (1, 2):
                iid = f'{pid}_{side}{k}'; q = int(rng.random() < 0.5)
                parts[part].append((pid, iid, q, gl, gr, gg))
                sub = {'training': 'regular-fundus-training', 'validation': 'regular-fundus-validation', 'evaluation': 'Online-Challenge1&2-Evaluation'}[part]
                files.append(f'{sub}/Images/{pid}/{iid}.jpg'); X.append(x_of(a, gg, kind))
    for part in ('training', 'validation'):
        t = pd.DataFrame([{'patient_id': p, 'image_id': iid, 'image_path': '', 'Overall quality': q, 'left_eye_DR_Level': gl if '_l' in iid else np.nan,
                           'right_eye_DR_Level': gr if '_r' in iid else np.nan, 'patient_DR_Level': max(gl, gr)} for p, iid, q, gl, gr, _ in parts[part]])
        (dd / f'regular-fundus-{part}').mkdir(); t.to_csv(dd / f'regular-fundus-{part}' / f'regular-fundus-{part}.csv', index=False)
    ev = dd / 'Online-Challenge1&2-Evaluation'; ev.mkdir()
    pd.DataFrame({'image_id': [r[1] for r in parts['evaluation']], 'DR_Levels': [r[5] for r in parts['evaluation']]}).to_excel(ev / 'Challenge1_labels.xlsx', index=False)
    pd.DataFrame({'image_id': [r[1] for r in parts['evaluation']], 'Overall quality': [r[2] for r in parts['evaluation']]}).to_excel(ev / 'Challenge2_labels.xlsx', index=False)
    X = np.array(X, np.float32)
    for mdl, Xm in (('retfound', X), ('dinov2', X + rng.normal(0, .3, X.shape).astype(np.float32))):
        np.save(fo / f'deepdrid_{mdl}_pf08.npy', Xm); pd.DataFrame({'file': files}).to_csv(fo / f'deepdrid_{mdl}_pf08_rows.csv', index=False)
    # independent count with acceptable photographs only (quality 1): an eye counts if at least one of its photographs is acceptable
    acc = {}
    for part in parts.values():
        for pid, iid, q, gl, gr, gg in part:
            if q == 1: acc.setdefault((pid, part is parts['evaluation'], part is parts['validation']), {})[iid.split('_')[1][0]] = gg
    two = [v for v in acc.values() if len(v) == 2]
    ACC_TRUE = (sum(1 for v in two if max(v.values()) > 0 and min(v.values()) == 0), sum(1 for v in two if max(v.values()) == 0))
    return {'odir': (N['clear'], N['control']), 'deepdrid': (dk.count('clear'), dk.count('control')), 'deepdrid acceptable': ACC_TRUE}

def run(cells, M, seeds='(2027, 1, 2)', jobs=1, boot=300, expected=None):
    ns = {'__name__': '__main__'}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            c = c.replace("'/kaggle/input'", f"'{M}'").replace("'/kaggle/working/", f"'{M}/out/")
            c = c.replace('SEED, K, BOOT, MASK = 2027, 5, 2000, 10', f'SEED, K, BOOT, MASK = 2027, 5, {boot}, 10').replace('S2_SEEDS = (1, 2, 3, 4, 5)', 'S2_SEEDS = (1,)')
            c = c.replace('SEEDS = (2027, 1, 2, 3, 4, 5, 6, 7, 8, 9)', f'SEEDS = {seeds}').replace('N_JOBS = 4', f'N_JOBS = {jobs}')
            if expected: c = c.replace("EXPECTED = {'odir': (437, 2366), 'deepdrid': (131, 161), 'deepdrid acceptable': (33, 36)}", f'EXPECTED = {expected}')
            exec(c, ns)
    return buf.getvalue(), ns

fails = []
def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name)
    if not ok: fails.append(name)
P9 = code('pf09_replication_analysis_cpu.ipynb')
for label, rho, g in (('A', 0.7, 0.0), ('B', 0.0, 1.5)):
    M = pathlib.Path(tempfile.mkdtemp()); truth = make(M, rho, g, 7)
    t0 = time.time(); out, ns = run(P9, M, expected=truth); T = pd.read_csv(M / 'out' / 'pf09_outputs' / 'pf09_results.csv')
    get = lambda a, d, q: T[(T.analysis == a) & (T.dataset == d) & (T.quantity == q)].iloc[0]
    print(f'--- scenario {label} ({time.time() - t0:.0f} s)')
    check(f"{label}: label-only counts equal the design {truth}", 'loader does not' not in out)
    for d in ('odir', 'deepdrid'):
        r = get('replication primary (10 seeds)', d, 'main')
        check(f'{label} {d}: clear pairs {r.clear_pairs} == {truth[d][0]}, controls {r.control_people} == {truth[d][1]}', int(r.clear_pairs) == truth[d][0] and int(r.control_people) == truth[d][1])
    c = lambda q: get('replication primary (10 seeds)', 'combined new', q)
    print(T[(T.dataset == 'combined new') & T.quantity.isin(['main', 'C3-C2', 'C2-C1'])].to_string(index=False))
    if label == 'A':
        check('A: C2 minus C1 negative (interval below zero)', c('C2-C1').ci_high < 0)
        check('A: C3 minus C2 near zero (interval includes zero or |est| < 0.03)', c('C3-C2').ci_low <= 0 <= c('C3-C2').ci_high or abs(c('C3-C2').estimate) < 0.03)
    else:
        check('B: C3 minus C2 positive (interval above zero)', c('C3-C2').ci_low > 0)
    check(f'{label}: all R analyses present', all(any(T.analysis.str.startswith(p)) for p in ('R1', 'R2', 'R3', 'R4', 'R5')))
    r1 = get('R1 ODIR-5K other eye "normal fundus" only', 'odir', 'main')
    check(f'{label}: R1 pairs {r1.clear_pairs} == clear pairs with normal other eye {N["clear"] - len(range(0, N["clear"], 3))}', int(r1.clear_pairs) == N['clear'] - len(range(0, N['clear'], 3)))
    check(f'{label}: R2 uses fewer pairs than primary', int(get('R2 DeepDRiD acceptable quality only', 'deepdrid', 'main').clear_pairs) < truth['deepdrid'][0])
    # seed averaging equals the mean of single-seed estimates (point values)
    single = [ns['concord'](np.ones((1, m['n'])), np.ones((1, m['nc'])), m)['main'][0] for m in ns['MAT']['odir']]
    check(f'{label}: seed-averaged point equals mean of single seeds', abs(np.mean(single) - ns['RES']['odir'][0]['main']) < 1e-12)
    if label == 'A':
        _, ns2 = run(P9[:7], M, jobs=2, expected=truth)
        check('A: joblib path equals serial path', abs(ns2['RES']['odir'][0]['main'] - ns['RES']['odir'][0]['main']) < 1e-12 and np.allclose(ns2['RES']['odir'][1]['main'], ns['RES']['odir'][1]['main'], equal_nan=True))
        # pf09b on the pf04 mock data, then pf09c pooling
        MB = pathlib.Path(tempfile.mkdtemp()); m04.make(MB, rho, g, 7)
        outb, nsb = run(code('pf09b_brset_mbrset_10seeds_cpu.ipynb'), MB)
        Tb = pd.read_csv(MB / 'out' / 'pf09b_outputs' / 'pf09b_results.csv')
        check('pf09b: brset and mbrset rows present', set(Tb.dataset) >= {'brset', 'mbrset', 'combined first study'})
        MP = pathlib.Path(tempfile.mkdtemp()); (MP / 'a').mkdir(); (MP / 'b').mkdir()
        (MP / 'a' / 'pf09_primary_bootstrap.npz').write_bytes((M / 'out' / 'pf09_outputs' / 'pf09_primary_bootstrap.npz').read_bytes())
        (MP / 'b' / 'pf09b_bootstrap.npz').write_bytes((MB / 'out' / 'pf09b_outputs' / 'pf09b_bootstrap.npz').read_bytes())
        (MP / 'out').mkdir(); outc, nsc = run(code('pf09c_pooled_cpu.ipynb'), MP)
        Tp = pd.read_csv(MP / 'out' / 'pf09c_pooled.csv'); print(Tp.to_string(index=False))
        w = {n: float(nsc['Z'][f'{n}__weight']) for n in nsc['names']}
        manual = sum(w[n] * float(nsc['Z'][f'{n}__main__pt']) for n in w) / sum(w.values())
        check('pf09c: four datasets pooled, weighted mean correct', len(w) == 4 and abs(Tp.set_index('quantity').loc['main', 'estimate'] - round(manual, 4)) < 1e-9)
print('\nALL PASS' if not fails else f'\n{len(fails)} FAILED: {fails}')
