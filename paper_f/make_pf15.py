"""Builds the Paper 4 post hoc checks of 30 December 2026 (post hoc note 2). Nothing here changes a registered result.
pf15a_odir_audit_cpu.ipynb (ODIR-5K and DeepDRiD, posted pf09 cells run unchanged after a SHA-256 check):
  audit of ODIR-5K patient IDs, file names and identical image files (labels and image files only in MODE 'counts');
  near-identical photographs of different patient IDs (RETFound feature cosine similarity >= 0.999) and whether such pairs
  fall in different folds; P3, the primary ODIR-5K analysis with people who share a photograph with another person left out
  of the comparisons; P6, eye-level AUROC (mean over folds and 10 fold seeds) in ODIR-5K and DeepDRiD.
pf15b_messidor2_cohorts_cpu.ipynb (Messidor-2, posted pf12 cells run unchanged after a SHA-256 check):
  P4, Messidor-Extension examinations only (ADCIS: diabetic patients, Brest University Hospital); P5, Messidor-Original only;
  their difference; P6, eye-level AUROC in Messidor-2. A cohort is estimated only if it has at least 20 clear pairs.
Classifier, folds and scores are those of the posted primary analyses (frozen RETFound, 10 fold seeds); only comparison sets
change, and no model is refit. MODE 'counts' reads no feature and computes no score. Prints and saves aggregates only."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent

LOAD = r'''import glob, hashlib, json, os, pathlib, re, time
INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'
def posted(name, h):
    """The posted notebook, found by name and checked by SHA-256."""
    for f in sorted(glob.glob(INP_ROOT + '/**/' + name, recursive=True)):
        got = hashlib.sha256(open(f, 'rb').read()).hexdigest()
        if got.startswith(h): print(name, got[:16]); return [''.join(c['source']) for c in json.load(open(f))['cells'] if c['cell_type'] == 'code']
    raise AssertionError(f'{name} with SHA-256 {h} not found')
def run_cells(cs):
    for c in cs: exec(c.replace("'/kaggle/input'", repr(INP_ROOT)).replace("'/kaggle/working/", repr(WORK + '/')[:-1]), globals())
'''

AUX = r'''# shared post hoc helpers (MODE 'full')
def draws(n, keep, r):
    C = np.zeros((BOOT, n)); idx = np.flatnonzero(keep); C[:, idx] = r.multinomial(len(idx), np.full(len(idx), 1 / len(idx)), size=BOOT); return C
def estimate_subset(ms, keep_cp, keep_ct, focus=None, seed=SEED):
    """As pf09 estimate_seeds, resampling only the kept people; dropped people take no part as diseased or comparison eyes (as pf14)."""
    n, nc = ms[0]['n'], ms[0]['nc']; r = np.random.default_rng(seed)
    Cp, Cc = draws(n, keep_cp, r), draws(nc, keep_ct, r)
    pts = [concord(keep_cp[None, :].astype(float), keep_ct[None, :].astype(float), m, focus) for m in ms]
    bts = [concord(Cp, Cc, m, focus) for m in ms]
    return ({q: float(np.mean([p[q][0] for p in pts])) for q in QUANT}, {q: np.mean([b[q] for b in bts], axis=0) for q in QUANT})
AUC = []
def auroc_seeds(name, runs, seed=SEED):
    """Eye-level AUROC as in pf04 (all graded eyes, mean over folds), averaged over the fold seeds; people resampled, same draws for every seed."""
    es = []
    for r in runs:
        e = r['e'][['person', 'eye', 'grade']].copy()
        e['score'] = [r['es'][(q, i)] for q, i in zip(e.person, e.eye)]; e['fold'] = e.person.map(r['fold']).values
        es.append(e.reset_index(drop=True))
    people = np.array(sorted(es[0].person.unique()))
    assert all(len(e) == len(es[0]) and set(e.person) == set(people) for e in es)
    rng = np.random.default_rng(seed); D = [rng.choice(people, len(people)) for _ in range(BOOT)]
    pts, bts = [], []
    for e in es:
        y, s, f = (e.grade > 0).values, e.score.values, e.fold.values
        rows_of = {q: g.index.values for q, g in e.groupby('person')}
        def fm(ix): return np.mean([roc_auc_score(y[ix][f[ix] == k], s[ix][f[ix] == k]) for k in range(K) if len(set(y[ix][f[ix] == k])) == 2])
        pts.append(fm(np.arange(len(e)))); bts.append([fm(np.concatenate([rows_of[q] for q in d])) for d in D])
    pt, bt = float(np.mean(pts)), np.mean(bts, axis=0); lo, hi = np.percentile(bt, [2.5, 97.5])
    AUC.append({'analysis': 'P6 post hoc: eye-level AUROC (mean over folds and 10 fold seeds)', 'dataset': name, 'estimate': round(pt, 4),
                'ci_low': round(lo, 4), 'ci_high': round(hi, 4), 'eyes': S(len(es[0]))})
    print(f'{name} eye-level AUROC: {pt:.3f} ({lo:.3f} to {hi:.3f}), {S(len(es[0]))} eyes')
'''

A1 = r'''# pf15a: post hoc checks in ODIR-5K and DeepDRiD (post hoc note 2, 30 December 2026)
MODE = 'counts'           # 'counts' (labels and image files only: no feature read, no score) or 'full'
''' + LOAD + r'''cells = posted('pf09_replication_analysis_cpu.ipynb', '7f4c62165aeb6e5c')
run_cells(cells[:3])      # settings and input files, loaders (labels only), people
OUT = pathlib.Path(WORK + '/pf15a_outputs'); OUT.mkdir(parents=True, exist_ok=True)
x0, e0, p0 = build(IMG['odir'])
cp0, ct0 = p0[p0.type == 'clear'].index, p0[p0.type == 'control'].index
assert (len(cp0), len(ct0)) == (437, 2366), 'labels do not reproduce the posted counts'
# patient IDs and file names
t = pd.read_excel(FILES['data.xlsx']); ids = t.ID.astype(str)
name_ok = (t['Left-Fundus'].astype(str) == ids + '_left.jpg') & (t['Right-Fundus'].astype(str) == ids + '_right.jpg')
PERSON = {}
for i, l, r in zip(ids, t['Left-Fundus'].astype(str), t['Right-Fundus'].astype(str)): PERSON[l] = 'o' + i; PERSON[r] = 'o' + i
print('ODIR-5K rows', len(t), '| distinct patient IDs', ids.nunique(), '| photographs listed', len(PERSON))
print('rows whose file names are not "<ID>_left.jpg" and "<ID>_right.jpg":', S(int((~name_ok).sum())))
# identical image files (SHA-256 of the file bytes), original training images as used for the features
files = {os.path.basename(f): f for f in glob.glob(INP_ROOT + '/**/Training Images/*', recursive=True)}
missing = [f for f in PERSON if f not in files]
print('listed photographs without an image file:', S(len(missing)))
HASH = {f: hashlib.sha256(open(files[f], 'rb').read()).hexdigest() for f in PERSON if f in files}
byh = {}
for f, h in HASH.items(): byh.setdefault(h, []).append(f)
dup = [g for g in byh.values() if len(g) > 1]
cross = [g for g in dup if len({PERSON[f] for f in g}) > 1]
within = [g for g in dup if len({PERSON[f] for f in g}) == 1]
EXACT_PEOPLE = sorted({PERSON[f] for g in cross for f in g})
within_cp = sum(1 for g in within if PERSON[g[0]] in set(cp0))
print('groups of identical image files', S(len(dup)), '| across different patient IDs', S(len(cross)),
      f'({S(sum(len(g) for g in cross))} photographs, {S(len(EXACT_PEOPLE))} people: clear pairs {S(int(np.isin(cp0, EXACT_PEOPLE).sum()))}, control people {S(int(np.isin(ct0, EXACT_PEOPLE).sum()))})',
      '| left and right identical within one patient', S(len(within)), f'(clear pairs {S(within_cp)})')
COUNTS = {'rows': len(t), 'distinct_ids': int(ids.nunique()), 'name_mismatch': int((~name_ok).sum()), 'missing_files': len(missing),
          'identical_groups': len(dup), 'cross_id_groups': len(cross), 'cross_id_people': len(EXACT_PEOPLE),
          'cross_id_clear': int(np.isin(cp0, EXACT_PEOPLE).sum()), 'cross_id_control': int(np.isin(ct0, EXACT_PEOPLE).sum()),
          'within_person_groups': len(within), 'within_person_clear': within_cp}
pd.DataFrame([COUNTS]).map(S).to_csv(OUT / 'pf15a_counts.csv', index=False)
'''

A2 = r'''# MODE 'full': posted classifier, comparisons and fold-seed averaging; then P3 and P6
NEAR = 0.999   # cosine similarity of RETFound features; the threshold of the feature re-encoding check
if MODE == 'full':
    run_cells(cells[3:6])
''' + '\n'.join('    ' + l if l else l for l in AUX.splitlines()) + r'''
    t0 = time.time(); FO = features('odir', 'retfound'); RO = run_seeds(IMG['odir'], FO); MO = seed_matrices(RO)
    print(f'odir RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min')
    assert all(list(r['p'][r['p'].type == 'clear'].index) == list(cp0) and list(r['p'][r['p'].type == 'control'].index) == list(ct0) for r in RO)
    PR = estimate_seeds(MO); report('replication primary (10 seeds), rerun', 'odir', *PR, len(cp0), len(ct0))
    print('rerun main equals the posted pf09 value 0.1131:', round(PR[0]['main'], 4) == 0.1131)
    # near-identical photographs of different patient IDs
    rows, X = FO; keys = sorted(rows, key=rows.get); kp = np.array(['o' + k.split('_')[0] for k in keys])
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True); near = []
    for a in range(0, len(Xn), 1000):
        i, j = np.nonzero(Xn[a:a + 1000] @ Xn.T >= NEAR); i = i + a; k = j > i; near += list(zip(i[k], j[k]))
    near_cross = [(i, j) for i, j in near if kp[i] != kp[j]]
    NEAR_PEOPLE = sorted({kp[i] for p in near_cross for i in p})
    print(f'photograph pairs with feature cosine >= {NEAR}: across patient IDs {S(len(near_cross))} ({S(len(NEAR_PEOPLE))} people),',
          f'within one patient {S(len(near) - len(near_cross))}')
    DUP_PEOPLE = sorted(set(EXACT_PEOPLE) | set(NEAR_PEOPLE))
    PAIRS = {tuple(sorted((PERSON[a], PERSON[b]))) for g in cross for a in g for b in g if PERSON[a] != PERSON[b]} | {tuple(sorted((kp[i], kp[j]))) for i, j in near_cross}
    diff = {s: sum(1 for a, b in PAIRS if a in r['fold'].index and b in r['fold'].index and r['fold'][a] != r['fold'][b]) for s, r in zip(SEEDS, RO)}
    print('people sharing a photograph with another person:', S(len(DUP_PEOPLE)), f'(clear pairs {S(int(np.isin(cp0, DUP_PEOPLE).sum()))}, control people {S(int(np.isin(ct0, DUP_PEOPLE).sum()))})',
          '| person pairs', S(len(PAIRS)), '| pairs in different folds, by seed:', {s: S(n) for s, n in diff.items()})
    if DUP_PEOPLE:
        kc, kt = ~np.isin(cp0, DUP_PEOPLE), ~np.isin(ct0, DUP_PEOPLE)
        report('P3 post hoc: people sharing a photograph with another person left out', 'odir', *estimate_subset(MO, kc, kt), int(kc.sum()), int(kt.sum()))
    else:
        print('P3: no person shares a photograph with another person; nothing left out')
    auroc_seeds('odir', RO)
    t0 = time.time(); FD = features('deepdrid', 'retfound'); RD = run_seeds(IMG['deepdrid'], FD); MD = seed_matrices(RD)
    print(f'deepdrid RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min')
    PD = estimate_seeds(MD); report('replication primary (10 seeds), rerun', 'deepdrid', *PD, MD[0]['n'], MD[0]['nc'])
    print('rerun main equals the posted pf09 value 0.3668:', round(PD[0]['main'], 4) == 0.3668)
    auroc_seeds('deepdrid', RD)
    T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf15a_results.csv', index=False); pd.DataFrame(AUC).to_csv(OUT / 'pf15a_auroc.csv', index=False)
    with pd.option_context('display.width', 200): print(T.to_string(index=False)); print(pd.DataFrame(AUC).to_string(index=False))
print('pf15a done, mode', MODE)
'''

B1 = r'''# pf15b: post hoc checks in Messidor-2 (post hoc note 2, 30 December 2026)
MODE = 'counts'           # 'counts' (labels only: no feature read, no score) or 'full'
MIN_PAIRS = 20            # a cohort is estimated only with at least this many clear pairs
''' + LOAD + r'''cells = posted('pf12_messidor2_analysis_cpu.ipynb', '0204a1bd3da9414a')
run_cells(cells[:3])      # settings and input files, loader (labels only), people
OUT = pathlib.Path(WORK + '/pf15b_outputs'); OUT.mkdir(parents=True, exist_ok=True)
x0, e0, p0 = build(IMG['messidor2'])
cp0, ct0 = p0[p0.type == 'clear'].index, p0[p0.type == 'control'].index
assert (len(cp0), len(ct0)) == (119, 447), 'labels do not reproduce the posted counts'
# cohort of each examination from its file names (ADCIS: Messidor-Original PNG, Messidor-Extension JPG), same row order as the loader
pairs = table(FILES['messidor-2.csv']); left, right = [next(c for c in pairs.columns if s in c) for s in ('left', 'right')]
ext = lambda s: os.path.splitext(str(s).strip())[1].lower()
COH = {}
for i, r in pairs.reset_index(drop=True).iterrows():
    a, b = ext(r[left]), ext(r[right])
    COH[f'm{i}'] = 'extension' if a == b == '.jpg' else 'original' if a == b == '.png' else 'mixed'
coh = pd.Series(COH)
EXT_CP, EXT_CT = np.array([COH[q] == 'extension' for q in cp0]), np.array([COH[q] == 'extension' for q in ct0])
ORI_CP, ORI_CT = np.array([COH[q] == 'original' for q in cp0]), np.array([COH[q] == 'original' for q in ct0])
print('examinations by cohort:', {k: S(v) for k, v in coh.value_counts().items()})
print('Messidor-Extension: clear pairs', S(EXT_CP.sum()), '| control people', S(EXT_CT.sum()))
print('Messidor-Original: clear pairs', S(ORI_CP.sum()), '| control people', S(ORI_CT.sum()))
COUNTS = {'extension_exams': int((coh == 'extension').sum()), 'original_exams': int((coh == 'original').sum()), 'mixed_exams': int((coh == 'mixed').sum()),
          'extension_clear': int(EXT_CP.sum()), 'extension_control': int(EXT_CT.sum()), 'original_clear': int(ORI_CP.sum()), 'original_control': int(ORI_CT.sum())}
pd.DataFrame([COUNTS]).map(S).to_csv(OUT / 'pf15b_counts.csv', index=False)
'''

B2 = r'''# MODE 'full': posted classifier, comparisons and fold-seed averaging; then P4, P5 and P6
if MODE == 'full':
    run_cells(cells[3:6])
''' + '\n'.join('    ' + l if l else l for l in AUX.splitlines()) + r'''
    t0 = time.time(); FM = features('messidor2', 'retfound'); RM = run_seeds(IMG['messidor2'], FM); MM = seed_matrices(RM)
    print(f'messidor2 RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min')
    assert all(list(r['p'][r['p'].type == 'clear'].index) == list(cp0) and list(r['p'][r['p'].type == 'control'].index) == list(ct0) for r in RM)
    PR = estimate_seeds(MM); report('replication primary (10 seeds), rerun', 'messidor2', *PR, len(cp0), len(ct0))
    print('rerun main equals the posted pf12 value 0.1597:', round(PR[0]['main'], 4) == 0.1597)
    SUB = {}
    for label, kc, kt, sd in (('P4 post hoc: Messidor-Extension only', EXT_CP, EXT_CT, SEED), ('P5 post hoc: Messidor-Original only', ORI_CP, ORI_CT, SEED + 1)):
        if kc.sum() >= MIN_PAIRS:
            SUB[label] = estimate_subset(MM, kc, kt, seed=sd); report(label, 'messidor2', *SUB[label], int(kc.sum()), int(kt.sum()))
        else:
            print(label, f'not estimated: fewer than {MIN_PAIRS} clear pairs')
    if len(SUB) == 2:   # disjoint people, independent resamples
        (pa, ba), (po, bo) = SUB.values()
        report('P4 minus P5 post hoc: Extension minus Original', 'messidor2', {q: pa[q] - po[q] for q in QUANT}, {q: ba[q] - bo[q] for q in QUANT},
               int(EXT_CP.sum()) + int(ORI_CP.sum()), int(EXT_CT.sum()) + int(ORI_CT.sum()))
    auroc_seeds('messidor2', RM)
    T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf15b_results.csv', index=False); pd.DataFrame(AUC).to_csv(OUT / 'pf15b_auroc.csv', index=False)
    with pd.option_context('display.width', 200): print(T.to_string(index=False)); print(pd.DataFrame(AUC).to_string(index=False))
print('pf15b done, mode', MODE)
'''

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
def write(fname, title, cells):
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [title]}] + [cell(c) for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
    (HERE / fname).write_text(json.dumps(nb, indent=1))
if __name__ == '__main__':
    write('pf15a_odir_audit_cpu.ipynb', '# pf15a: ODIR-5K audit, P3 and P6 (post hoc note 2)\nCPU, no internet. Aggregates only. Keep private.', [A1, A2])
    write('pf15b_messidor2_cohorts_cpu.ipynb', '# pf15b: Messidor-2 cohorts P4 and P5, and P6 (post hoc note 2)\nCPU, no internet. Aggregates only. Keep private.', [B1, B2])
    print('written')
