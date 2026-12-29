"""Builds the Paper 4 Messidor-2 analysis (protocol amendment 1, section 4.3; amendment 3).
pf12a_messidor2_features_gpu.ipynb: RETFound and DINOv2 features for the Messidor-2 photographs, from pf08 with only the file list changed.
pf12_messidor2_analysis_cpu.ipynb: Messidor-2 with 10 fold seeds; the three new datasets combined with the saved pf09 aggregates; R3 and R5.
pf12c_pooled_cpu.ipynb: pooled secondary analysis over the five datasets (pf09c with the Messidor-2 aggregates added).
pf04 cells 3 to 5 and the pf09 seed cell are copied unchanged. Prints and saves aggregates only."""
import ast, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
def assigned(path, names):
    return {n.targets[0].id: n.value.value for n in ast.parse((HERE / path).read_text()).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names}
PF04 = assigned('make_pf04.py', ('C3', 'C4', 'C5'))
PF09 = assigned('make_pf09.py', ('P1', 'MS', 'C_POOL'))

def swap(text, old, new):
    assert text.count(old) == 1, f'expected one match for: {old[:60]}'
    return text.replace(old, new)

# features: pf08 with the ODIR-5K and DeepDRiD file lists replaced by the Messidor-2 photographs (extracted by pf11)
F = (HERE / 'pf08_replication_features_gpu.py').read_text()
start = F.index('# ODIR-5K original training images'); end = F.index("IMAGENET_MEAN")
F = F[:start] + '''# Messidor-2 photographs (ADCIS), as extracted by the pf11 notebook; one photograph per eye
m2 = sorted(f for f in glob.glob(INP + '/**/messidor2/**/*', recursive=True) if f.lower().endswith(('.png', '.jpg', '.jpeg')))
sets = {'messidor2': (pd.DataFrame({'file': [os.path.basename(p) for p in m2]}), m2)}
print('torch', torch.__version__, '| timm', timm.__version__, '| GPU', torch.cuda.is_available())
print('Messidor-2 photographs', len(m2)); assert len(m2) == N_PHOTOS, 'unexpected number of Messidor-2 photographs'
''' + F[end:]
F = swap(F, "INP = '/kaggle/input';", "N_PHOTOS = 1748\nINP = '/kaggle/input';")
F = swap(F, "f'{name}_{tag}_pf08.npy'", "f'{name}_{tag}_pf12.npy'")
F = swap(F, "f'{name}_{tag}_pf08_rows.csv'", "f'{name}_{tag}_pf12_rows.csv'")
F = swap(F, "print('pf08 done')", "print('pf12a done')")
F = '# pf12a: Messidor-2 features (amendment 3). pf08 unchanged apart from the file list and the output names.\n' + F

Q1 = swap(PF09['P1'], "OUT = pathlib.Path('/kaggle/working/pf09_outputs')", "OUT = pathlib.Path('/kaggle/working/pf12_outputs')")
Q1 = swap(Q1, """FILES = {k: find(k) for k in ('data.xlsx', 'regular-fundus-training.csv', 'regular-fundus-validation.csv', 'Challenge1_labels.xlsx', 'Challenge2_labels.xlsx',
         *[f'{d}_{m}_pf08{x}' for d in ('odir', 'deepdrid') for m in ('retfound', 'dinov2') for x in ('.npy', '_rows.csv')])}""",
          """FILES = {k: find(k) for k in ('messidor-2.csv', 'messidor_data.csv', 'pf09_primary_bootstrap.npz',
         *[f'messidor2_{m}_pf12{x}' for m in ('retfound', 'dinov2') for x in ('.npy', '_rows.csv')])}""")
Q1 = Q1.replace('# Cell 1 - settings and input files (constants as in pf04; 10 fold seeds fixed by amendment 1)',
                '# Cell 1 - settings and input files (constants as in pf04 and pf09; 10 fold seeds fixed by amendment 1)')

Q2 = r'''# Cell 2 - one row per photograph, with its feature row (Messidor-2; amendment 1, 4.3 and amendment 3)
import csv, io
def table(path):
    t = open(path, encoding='utf-8-sig').read()
    r = list(csv.reader(io.StringIO(t), csv.Sniffer().sniff(t.splitlines()[0], delimiters=',;\t')))
    return pd.DataFrame(r[1:], columns=[c.strip().lower() for c in r[0]])
stem = lambda s: os.path.splitext(os.path.basename(str(s).strip()))[0].lower()
def messidor_images():
    pairs, g = table(FILES['messidor-2.csv']), table(FILES['messidor_data.csv'])
    left, right = [next(c for c in pairs.columns if s in c) for s in ('left', 'right')]
    g = g.assign(key=g.image_id.map(stem), grade=pd.to_numeric(g.adjudicated_dr_grade, errors='coerce'),
                 gradable=pd.to_numeric(g.adjudicated_gradable, errors='coerce') == 1).set_index('key')
    rows = []
    for i, r in pairs.reset_index(drop=True).iterrows():   # the pair list has no patient identifier: one examination is one person
        for eye, col in (('left', left), ('right', right)):
            k = stem(r[col]); rows.append((k, f'm{i}', eye, g.grade.get(k, np.nan), bool(g.gradable.get(k, False))))
    d = pd.DataFrame(rows, columns=['key', 'person', 'eye', 'grade', 'adequate'])
    d['camera'] = 'na'; d['age'] = np.nan; d['sex'] = np.nan; d['diabetes'] = 1.0
    return d[d.grade.notna()].reset_index(drop=True)
def features(name, model):
    rows = pd.read_csv(FILES[f'{name}_{model}_pf12_rows.csv']).file.map(stem)
    X = np.load(FILES[f'{name}_{model}_pf12.npy'])
    assert len(rows) == len(X) and rows.is_unique, f'{name} {model}: keys and rows do not match'
    return dict(zip(rows, range(len(rows)))), X.astype(np.float32)
IMG = {'messidor2': messidor_images()}
for n, d in IMG.items(): print(f'{n}: graded photographs {len(d)}, gradable {int(d.adequate.sum())}, people {d.person.nunique()}')
'''

Q7 = r'''# Cell 7 - Messidor-2 (RETFound, 10 seeds); the three new datasets combined; second named result
EXPECTED = {'messidor2': (119, 447)}   # amendment 3, label-only counts (pf11)
def counts(d): p = build(d)[2]; return int((p.type == 'clear').sum()), int((p.type == 'control').sum())
GOT = {'messidor2': counts(IMG['messidor2'])}
print('clear pairs and control people from labels:', GOT, '| amendment 3:', EXPECTED); assert GOT == EXPECTED, 'loader does not reproduce the posted counts'
FEAT = {('messidor2', m): features('messidor2', m) for m in ('retfound', 'dinov2')}
t0 = time.time(); RUNS = {('messidor2', 'retfound'): run_seeds(IMG['messidor2'], FEAT[('messidor2', 'retfound')])}
print(f'messidor2 RETFound, 10 seeds: {(time.time() - t0) / 60:.1f} min | penalty chosen (folds x seeds): {penalties(RUNS[("messidor2", "retfound")])}')
MAT = {'messidor2': seed_matrices(RUNS[('messidor2', 'retfound')])}
RES = {'messidor2': estimate_seeds(MAT['messidor2'])}
W = {'messidor2': MAT['messidor2'][0]['n']}; NC = {'messidor2': MAT['messidor2'][0]['nc']}
report('replication primary (10 seeds)', 'messidor2', *RES['messidor2'], W['messidor2'], NC['messidor2'])
# ODIR-5K and DeepDRiD from the saved pf09 aggregates (the same code, seeds and bootstrap size)
Z = dict(np.load(FILES['pf09_primary_bootstrap.npz']))
for n in ('odir', 'deepdrid'):
    RES[n] = ({q: float(Z[f'{n}__{q}__pt']) for q in QUANT}, {q: Z[f'{n}__{q}__bt'] for q in QUANT})
    W[n] = int(Z[f'{n}__weight']); NC[n] = int(Z[f'{n}__controls'])
NEW = ('odir', 'deepdrid', 'messidor2')
CPT, CBT = combine({n: RES[n] for n in NEW}, {n: W[n] for n in NEW})
report('replication primary (10 seeds)', 'combined new (three datasets)', CPT, CBT, sum(W[n] for n in NEW), sum(NC[n] for n in NEW))
lo, hi = ci(CBT['main'])
print(f"\nMAIN RESULT (C3 minus C1, ODIR-5K, DeepDRiD and Messidor-2 combined): {CPT['main']:.3f} (95% CI {lo:.3f} to {hi:.3f}): {verdict(lo, hi)}")
l2, h2 = ci(CBT['C3-C2'])
print(f"SECOND NAMED RESULT (C3 minus C2, combined): {CPT['C3-C2']:.3f} (95% CI {l2:.3f} to {h2:.3f}): {verdict(l2, h2)}")
for q in ('C2-C1', 'C1', 'C2', 'C3'):
    l3, h3 = ci(CBT[q]); print(f'  {q}: {CPT[q]:.3f} ({l3:.3f} to {h3:.3f})')
for q in ('main', 'C3-C2'):
    l4, h4 = ci(RES['messidor2'][1][q]); print(f"  messidor2 {q}: {RES['messidor2'][0][q]:.3f} ({l4:.3f} to {h4:.3f}): {verdict(l4, h4)}")
DISAGREE = {(a, b): agreement(RES, a, b) for a, b in (('odir', 'deepdrid'), ('odir', 'messidor2'), ('deepdrid', 'messidor2'))}
np.savez(OUT / 'pf12_primary_bootstrap.npz', **{f'messidor2__{q}__{k}': (RES['messidor2'][0][q] if k == 'pt' else RES['messidor2'][1][q]) for q in QUANT for k in ('pt', 'bt')},
         messidor2__weight=W['messidor2'], messidor2__controls=NC['messidor2'])
print(f'primary analysis done: {(time.time() - t0) / 60:.1f} min')
'''

Q8 = r'''# Cell 8 - sensitivity analyses for Messidor-2 (amendment 1, 4.4; amendment 3): R3 DINOv2 and R5 unweighted mean.
# R1 and R2 concern ODIR-5K and DeepDRiD only; R4 is not possible because Messidor-2 records no age.
RUNS[('messidor2', 'dinov2')] = run_seeds(IMG['messidor2'], FEAT[('messidor2', 'dinov2')]); m3 = seed_matrices(RUNS[('messidor2', 'dinov2')])
report('R3 DINOv2', 'messidor2', *estimate_seeds(m3), m3[0]['n'], m3[0]['nc'])
report('R5 unweighted mean', 'combined new (three datasets)', *combine({n: RES[n] for n in NEW}, {n: 1 for n in NEW}), sum(W[n] for n in NEW), sum(NC[n] for n in NEW))
'''

Q9 = r'''# Cell 9 - save aggregates
T = pd.DataFrame(ROWS); T.to_csv(OUT / 'pf12_results.csv', index=False)
with pd.option_context('display.max_rows', 500, 'display.width', 200):
    print(T[T.quantity.isin(['main', 'C3-C2', 'C2-C1'])].to_string(index=False))
print('\nAggregates only. Groups of 1 to 9 are shown as <10.')
'''

C_POOL5 = swap(PF09['C_POOL'], "OUT = '/kaggle/working/pf09c_pooled.csv'", "OUT = '/kaggle/working/pf12c_pooled.csv'")
C_POOL5 = swap(C_POOL5, "glob.glob(INP + '/**/pf09b_bootstrap.npz', recursive=True)",
               "glob.glob(INP + '/**/pf09b_bootstrap.npz', recursive=True) + glob.glob(INP + '/**/pf12_primary_bootstrap.npz', recursive=True)")
C_POOL5 = swap(C_POOL5, 'assert len(names) >= 4', 'assert len(names) == 5')
C_POOL5 = C_POOL5.replace('# pf09c - pooled secondary analysis (amendment 1, 4.2)', '# pf12c - pooled secondary analysis (amendment 1, 4.2) with Messidor-2 (amendment 3)')

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
def write(fname, title, cells):
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [title]}] + [cell(c) for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
    (HERE / fname).write_text(json.dumps(nb, indent=1))
if __name__ == '__main__':
    write('pf12a_messidor2_features_gpu.ipynb', '# pf12a: Messidor-2 features (amendment 3)\nGPU, no internet. No label is read. Keep private.', [F])
    write('pf12_messidor2_analysis_cpu.ipynb', '# pf12: Messidor-2 analysis (amendments 1 and 3)\nCPU, no internet. Aggregates only. Keep private.',
          [Q1, Q2, PF04['C3'], PF04['C4'], PF04['C5'], PF09['MS'], Q7, Q8, Q9])
    write('pf12c_pooled_cpu.ipynb', '# pf12c: pooled secondary analysis with Messidor-2 (amendments 1 and 3)\nReads saved aggregates only.', [C_POOL5])
    print('written')
