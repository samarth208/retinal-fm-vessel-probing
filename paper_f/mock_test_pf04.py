"""Mock test of pf04 on invented data with known structure (no real data).
Scenario A: a person's two eyes share most of their feature variation and no person-level shift: C2 minus C1 must be negative, C3 minus C2 near zero.
Scenario B: a strong shift shared by both eyes of affected people: C3 minus C2 must be positive."""
import json, pathlib, tempfile, io, contextlib, sys
import numpy as np, pandas as pd
H = pathlib.Path(__file__).resolve().parent
cells = [''.join(c['source']) for c in json.load(open(H / 'pf04_which_eye_analysis_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']

def make(M, rho, g, seed):
    rng = np.random.default_rng(seed); D = 16
    u = rng.normal(size=D); u /= np.linalg.norm(u); v = rng.normal(size=D); v /= np.linalg.norm(v)
    def feats(n_people, per_eye, kinds):
        rows = []
        for i, kind in enumerate(kinds):
            a = rng.normal(0, np.sqrt(rho), D)
            grades = {'clear': (2, 0), 'both': (2, 1), 'control': (0, 0), 'nodm': (0, 0)}[kind]
            for e, gr in enumerate(grades):
                for k in range(per_eye):
                    x = a + rng.normal(0, np.sqrt(1 - rho), D) + 1.2 * u * (gr > 0) + g * v * (kind in ('clear', 'both'))
                    rows.append((i, e, gr, kind, x))
        return rows
    # BRSET
    kinds = ['clear'] * 150 + ['both'] * 80 + ['control'] * 300 + ['nodm'] * 60
    rows = feats(len(kinds), 1, kinds)
    b = pd.DataFrame({'image_id': [f'img{j:05d}' for j in range(len(rows))], 'patient_id': [r[0] for r in rows], 'exam_eye': [r[1] + 1 for r in rows],
                      'DR_ICDR': [r[2] for r in rows], 'quality': 'Adequate', 'camera': rng.choice(['Canon CR', 'NIKON NF5050'], len(rows)),
                      'patient_age': [50 + (r[0] % 30) for r in rows], 'patient_sex': [1 + r[0] % 2 for r in rows],
                      'diabetes': ['no' if r[3] == 'nodm' else 'yes' for r in rows]})
    bd = M / 'datasets' / 'o' / 'brset'; bd.mkdir(parents=True); b.to_csv(bd / 'labels_brset.csv', index=False)
    X = np.stack([r[4] for r in rows]).astype(np.float32)
    split = np.array(['train', 'val', 'test'])[rng.integers(0, 3, len(rows))]
    nb = M / 'notebooks' / 'o' / 'baseline'; nb.mkdir(parents=True)
    pd.DataFrame({'image_id': b.image_id, 'split': split}).to_csv(nb / 'brset_index.csv', index=False)
    fo = M / 'notebooks' / 'o' / 'feats'; fo.mkdir(parents=True)
    for s in ('train', 'val', 'test'):
        np.save(fo / f'brset_{s}_retfound_official.npy', X[split == s]); np.save(fo / f'brset_{s}_dinov2_official.npy', X[split == s] + rng.normal(0, .3, X[split == s].shape).astype(np.float32))
    # mBRSET, two photographs per eye
    kinds = ['clear'] * 120 + ['both'] * 60 + ['control'] * 200
    rows = feats(len(kinds), 2, kinds)
    files = [f'{r[0]}.{"rl"[r[1]]}{j % 2}.jpg' for j, r in enumerate(rows)]
    m = pd.DataFrame({'patient': [r[0] for r in rows], 'file': files, 'laterality': ['right' if r[1] == 0 else 'left' for r in rows],
                      'final_icdr': [r[2] for r in rows], 'final_quality': 'yes', 'age': [55 + r[0] % 25 for r in rows], 'sex': [['male', 'female'][r[0] % 2] for r in rows],
                      'dm_time': [r[0] % 20 for r in rows], 'insulin': [['yes', 'no'][r[0] % 2] for r in rows]})
    md = M / 'datasets' / 'o' / 'mbrset'; (md / 'images').mkdir(parents=True); m.to_csv(md / 'labels_mbrset.csv', index=False)
    for f in files: (md / 'images' / f).write_bytes(b'')
    Xm = np.stack([r[4] for r in rows]).astype(np.float32)
    pd.DataFrame({'file': [f[:-4] for f in files]}).to_csv(fo / 'mbrset_retfound_official_v2_rows.csv', index=False)
    np.save(fo / 'mbrset_retfound_official_v2.npy', Xm); np.save(fo / 'mbrset_dinov2_official.npy', Xm + rng.normal(0, .3, Xm.shape).astype(np.float32))

def run(rho, g, seed):
    M = pathlib.Path(tempfile.mkdtemp()); make(M, rho, g, seed)
    ns = {}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            c = c.replace("'/kaggle/input'", f"'{M}'").replace("'/kaggle/working/pf04_outputs'", f"'{M}/out'")
            c = c.replace('SEED, K, BOOT, MASK = 2027, 5, 2000, 10', 'SEED, K, BOOT, MASK = 2027, 5, 300, 10').replace('S2_SEEDS = (1, 2, 3, 4, 5)', 'S2_SEEDS = (1,)')
            exec(c, ns)
    o = buf.getvalue(); T = pd.read_csv(M / 'out' / 'pf04_results.csv')
    get = lambda a, d, q: T[(T.analysis == a) & (T.dataset == d) & (T.quantity == q)].iloc[0]
    return o, T, get, ns

o, T, get, ns = run(rho=0.6, g=0.0, seed=1)
print(o[-1800:])
r21, r32, mn = get('primary', 'combined', 'C2-C1'), get('primary', 'combined', 'C3-C2'), get('primary', 'combined', 'main')
assert r21.ci_high < 0, 'A: C2 minus C1 should be negative'
assert r32.ci_low < 0.03 and r32.ci_high > -0.03, 'A: C3 minus C2 should be near zero'
assert abs(mn.estimate - (r21.estimate + r32.estimate)) < 1e-3, 'parts must add up to the main outcome'
assert str(get('primary', 'brset', 'main').clear_pairs) == '150' and str(get('primary', 'mbrset', 'main').clear_pairs) == '120'
assert str(get('primary', 'brset', 'main').control_people) == '300'
for a in ('S1 BRSET all graded photographs', 'S2 fold seed 1', 'S3 DINOv2 features', 'S4 mBRSET eye score as maximum',
          'S5 unweighted mean of datasets', 'S6 similar control people (same camera, age within 5 years)', 'severity: worse eye mild', 'severity: worse eye moderate or worse'):
    assert (T.analysis == a).any(), a
sec = pd.read_csv(pathlib.Path(ns['OUT']) / 'pf04_secondary.csv')
assert sec.estimate.notna().all() and len(sec) == 6
assert 'person-only model' in ' '.join(sec.analysis) and (sec.n.str.contains('C1 = 0.5')).sum() == 2
o2, T2, get2, _ = run(rho=0.0, g=1.0, seed=2)
r32b = get2('primary', 'combined', 'C3-C2')
assert r32b.ci_low > 0, 'B: C3 minus C2 should be positive'
print('scenario B: C3-C2 =', r32b.estimate, (r32b.ci_low, r32b.ci_high), '| C2-C1 =', get2('primary', 'combined', 'C2-C1').estimate)
print('MOCK TEST PASSED')
