"""Builds notebooks/pd16_table1_counts_cpu.ipynb: patient characteristics by image group. Aggregates only, no vessel result is read."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Inputs: frozen image lists and AutoMorph quality grades
import os, sys, pathlib
import numpy as np, pandas as pd
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pd16_outputs'); OUT.mkdir(parents=True, exist_ok=True)
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__)
WANT = {'pd01_outputs', 'seg_orig', *(f'm3_seg_orig_{i}' for i in range(3))}; found = {}
for root, dirs, _ in os.walk(INP):
    for d in dirs:
        if d in WANT: found.setdefault(d, os.path.join(root, d))
    dirs[:] = [d for d in dirs if d not in WANT and d != 'fundus_photos' and not d.startswith('chunk')]
assert set(found) == WANT, WANT - set(found)
base_id = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0].split('__')[0]
grade = pd.concat([pd.read_csv(found[f'm3_seg_orig_{i}'] + '/ALL_results_ensemble.csv') for i in range(3)], ignore_index=True); grade['image_id'] = grade.Name.map(base_id); grade = grade.drop_duplicates('image_id').set_index('image_id').Prediction.astype(int)
crop = pd.concat([pd.read_csv(os.path.join(found['seg_orig'], x, 'M0', 'crop_info.csv')) for x in sorted(os.listdir(found['seg_orig'])) if os.path.isdir(os.path.join(found['seg_orig'], x))], ignore_index=True); measured = set(crop.Name.map(base_id))
F = found['pd01_outputs']; HELD, P1, R6 = (pd.read_csv(f'{F}/{n}.csv').set_index('image_id') for n in ('heldout', 'paper1_set', 'r6_set'))
'''
C2 = r'''# Image flow
c = HELD.complete.astype(bool); g = grade.reindex(HELD.index); m = pd.Series(HELD.index.isin(measured), HELD.index); n = lambda k: (int(k.sum()), int(HELD[k].patient_id.nunique()))
print('unseen: all', n(c | ~c), '| complete', n(c), '| complete, graded unusable', int((c & (g == 2)).sum()), '| complete, no measurement', int((c & ~m).sum()), '| used', n(c & (g != 2) & m), '| graded unusable in all', int((g == 2).sum()))
q = P1.complete.astype(bool); print('previously seen: all', len(P1), P1.patient_id.nunique(), '| complete', int(q.sum()), P1[q].patient_id.nunique())
COV = ['age', 'female', 'diabetes', 'any_dr', 'hypertension']
print('missing by covariate, unseen:', {v: int(HELD[v].isna().sum()) for v in COV}); print('missing by covariate, previously seen:', {v: int(P1[v].isna().sum()) for v in COV})
g6 = grade.reindex(R6.index); SETS = {'unseen': HELD[c & (g != 2) & m], 'previously seen': P1[q], 'main experiment': R6[g6.fillna(0) != 2]}
print({k: (len(v), v.patient_id.nunique()) for k, v in SETS.items()}); assert [len(v) for v in SETS.values()] == [1511, 1212, 1160], 'sets differ from pd11'
'''
C3 = r'''# Characteristics by group, as whole percentages so that small counts cannot be worked out from the totals. The mixed remainder group is not described.
MAIN = ['Canon 2390x1880', 'Canon 2420x1880', 'Canon 2984x2304', 'Canon 951x874']; YES = COV[1:]; rows = []
def pct(v): k = int(v.sum()); n = len(v); return 'fewer than 10 images' if k < 10 else 'all but fewer than 10' if n - k < 10 else f'{100*k/n:.0f}%'
for name, d in SETS.items():
    parts = [(k, d[d.grp == k]) for k in MAIN if (d.grp == k).any()]; first = d.groupby('patient_id').head(1)
    for unit, frame in (('images', d), ('patients', first)):
        for k, x in [(k, frame[frame.grp == k]) for k, _ in parts] + [('Total', frame)]:
            rows.append({'set': name, 'per': unit, 'group': k, 'n': len(x), 'age mean': round(x.age.mean(), 1), 'age SD': round(x.age.std(), 1), **{v: pct(x[v]) for v in YES}})
T = pd.DataFrame(rows); T.to_csv(OUT/'table1_percent.csv', index=False); print(T.to_string(index=False)); print('written', sorted(os.listdir(OUT)))
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.rstrip('\n').splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd16: patient characteristics for Table 1 (CPU)\n', 'Group totals only.']}] + [code(c) for c in (C1, C2, C3)], 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
if __name__ == '__main__': (ROOT/'notebooks'/'pd16_table1_counts_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
