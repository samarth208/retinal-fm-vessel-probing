"""Builds pf14_odir_posthoc_cpu.ipynb: two post hoc checks in ODIR-5K (correction note of 30 December 2026).
P1: R1 (clear pairs whose unaffected eye is "normal fundus" only) with control people also limited to those whose two eyes are
    both "normal fundus" only.
P2: people with a laser keyword in an eye without a retinopathy keyword left out (clear pairs: the unaffected eye; control people:
    either eye), as diseased eyes and as comparison eyes.
The classifier, folds and scores are those of the posted pf09 primary analysis (10 fold seeds); only the comparison sets change.
MODE 'counts' reads labels only (no feature is read, no score computed). Prints and saves aggregates only."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent

H1 = r'''# pf14: post hoc checks in ODIR-5K (correction note, 30 December 2026). Posted pf09 cells run unchanged after a SHA-256 check.
MODE = 'counts'           # 'counts' (labels only) or 'full'
import glob, hashlib, json, os, pathlib, re
INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'
POSTED = {'pf09_replication_analysis_cpu.ipynb': '7f4c62165aeb6e5c'}
CODE = os.path.dirname(sorted(glob.glob(INP_ROOT + '/**/pf09_code/make_pf09.py', recursive=True))[0])
for f, h in POSTED.items():
    got = hashlib.sha256(open(f'{CODE}/{f}', 'rb').read()).hexdigest(); print(f, got[:16]); assert got.startswith(h), f
cells = [''.join(c['source']) for c in json.load(open(f'{CODE}/pf09_replication_analysis_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
for c in cells[:3]:   # settings and input files, loaders (labels only), people
    exec(c.replace("'/kaggle/input'", repr(INP_ROOT)).replace("'/kaggle/working/", repr(WORK + '/')[:-1]), globals())
OUT = pathlib.Path(WORK + '/pf14_outputs'); OUT.mkdir(parents=True, exist_ok=True)

# labels: each eye's diagnostic keywords
t = pd.read_excel(FILES['data.xlsx']); KW = {}
for side, eye in (('Left', 'left'), ('Right', 'right')):
    for i, k in zip(t.ID, t[f'{side}-Diagnostic Keywords'].astype(str)): KW[('o' + str(i), eye)] = k.lower().replace('，', ',')
parts = lambda k: [s.strip() for s in k.split(',') if s.strip()]
laser = lambda k: any('laser' in s for s in parts(k))
normal = lambda k: k.strip() == 'normal fundus'
x0, e0, p0 = build(IMG['odir'])
cp0, ct0 = p0[p0.type == 'clear'].index, p0[p0.type == 'control'].index
ev0 = e0.set_index(['person', 'eye'])
UNAFF = {q: ev0.loc[q].grade.idxmin() for q in cp0}
R1_CP = np.array([OTHER_NORMAL[q] for q in cp0])
NORM_CT = np.array([normal(KW[(q, 'left')]) and normal(KW[(q, 'right')]) for q in ct0])
LAS_CP = np.array([laser(KW[(q, UNAFF[q])]) for q in cp0])
LAS_CT = np.array([laser(KW[(q, 'left')]) or laser(KW[(q, 'right')]) for q in ct0])
print('ODIR-5K from labels: clear pairs', S(len(cp0)), '| control people', S(len(ct0)))
print('P1: R1 clear pairs', S(R1_CP.sum()), '| control people with both eyes "normal fundus" only', S(NORM_CT.sum()))
print('P2: clear pairs with a laser keyword in the unaffected eye', S(LAS_CP.sum()), '| control people with a laser keyword in either eye', S(LAS_CT.sum()),
      '| left: clear pairs', S((~LAS_CP).sum()), ', control people', S((~LAS_CT).sum()))
kws = pd.Series([s for (q, eye), k in KW.items() for s in parts(k) if 'laser' in s]).value_counts()
print('keyword parts containing "laser", over all eyes:', {k: S(v) for k, v in kws.items()})
COUNTS = {'clear': len(cp0), 'control': len(ct0), 'p1_clear': int(R1_CP.sum()), 'p1_control': int(NORM_CT.sum()),
          'p2_clear': int((~LAS_CP).sum()), 'p2_control': int((~LAS_CT).sum())}
assert (COUNTS['clear'], COUNTS['control'], COUNTS['p1_clear']) == (437, 2366, 250), 'labels do not reproduce the posted counts'
'''

H2 = r'''# post hoc estimates (MODE 'full'): the pf09 primary RETFound runs, with the comparison sets restricted
if MODE == 'full':
    for c in cells[3:6]:   # frozen classifier, comparisons and bootstrap, fold-seed averaging: unchanged
        exec(c.replace("'/kaggle/input'", repr(INP_ROOT)).replace("'/kaggle/working/", repr(WORK + '/')[:-1]), globals())
    import time
    t0 = time.time(); FEAT = features('odir', 'retfound'); RUNS = run_seeds(IMG['odir'], FEAT); MAT = seed_matrices(RUNS)
    print(f'odir RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min')
    assert all(list(r['p'][r['p'].type == 'clear'].index) == list(cp0) and list(r['p'][r['p'].type == 'control'].index) == list(ct0) for r in RUNS)
    def draws(n, keep, r):
        C = np.zeros((BOOT, n)); idx = np.flatnonzero(keep); C[:, idx] = r.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=BOOT); return C
    def estimate_subset(ms, keep_cp, keep_ct, focus=None, seed=SEED):
        """As pf09 estimate_seeds, resampling only the kept people; dropped people take no part as diseased or comparison eyes."""
        n, nc = ms[0]['n'], ms[0]['nc']; r = np.random.default_rng(seed)
        Cp, Cc = draws(n, keep_cp, r), draws(nc, keep_ct, r)
        pts = [concord(keep_cp[None, :].astype(float), keep_ct[None, :].astype(float), m, focus) for m in ms]
        bts = [concord(Cp, Cc, m, focus) for m in ms]
        return ({q: float(np.mean([p[q][0] for p in pts])) for q in QUANT}, {q: np.mean([b[q] for b in bts], axis=0) for q in QUANT})
    ALL_CP, ALL_CT = np.ones(len(cp0), bool), np.ones(len(ct0), bool)
    report('replication primary (10 seeds), rerun', 'odir', *estimate_seeds(MAT), len(cp0), len(ct0))
    report('P1 post hoc: R1 and control people with both eyes normal fundus', 'odir', *estimate_subset(MAT, ALL_CP, NORM_CT, focus=R1_CP), int(R1_CP.sum()), int(NORM_CT.sum()))
    report('P2 post hoc: no laser keyword in an eye without retinopathy', 'odir', *estimate_subset(MAT, ~LAS_CP, ~LAS_CT), int((~LAS_CP).sum()), int((~LAS_CT).sum()))
    T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf14_results.csv', index=False)
    with pd.option_context('display.width', 200): print(T.to_string(index=False))
pd.DataFrame([COUNTS]).map(S).to_csv(OUT / 'pf14_counts.csv', index=False)
print('pf14 done, mode', MODE)
'''

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pf14: post hoc checks in ODIR-5K\nCPU, no internet. Aggregates only. Keep private.']}, cell(H1), cell(H2)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
(HERE / 'pf14_odir_posthoc_cpu.ipynb').write_text(json.dumps(nb, indent=1))
print('written')
