# pf05: participant characteristics and flow counts (labels only; no image, feature or model). Added after pf04, descriptive.
import glob, os, numpy as np, pandas as pd
INP = os.environ.get('PF05_INPUT', '/kaggle/input'); MASK = 10
S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
LABELS = {}
for p in sorted(glob.glob(INP + '/**/*.csv', recursive=True)):
    try: c = set(pd.read_csv(p, nrows=0).columns)
    except Exception: continue
    if 'brset' not in LABELS and {'image_id', 'patient_id', 'exam_eye', 'DR_ICDR'} <= c and 'split' not in c: LABELS['brset'] = p
    if 'mbrset' not in LABELS and {'patient', 'file', 'laterality', 'final_icdr'} <= c and 'split' not in c: LABELS['mbrset'] = p
assert set(LABELS) == {'brset', 'mbrset'}, LABELS
YES, NO = ('yes', '1', '1.0', 'true', 'sim'), ('no', '0', '0.0', 'false', 'nao', 'não')
yn = lambda s: pd.Series(np.where(s.astype(str).str.strip().str.lower().isin(YES), 1.0, np.where(s.astype(str).str.strip().str.lower().isin(NO), 0.0, np.nan)), index=s.index)
num = lambda s: pd.to_numeric(s, errors='coerce')
def images(name):
    t = pd.read_csv(LABELS[name])
    if name == 'brset':   # PhysioNet: patient_sex 1 = male, 2 = female
        d = pd.DataFrame({'person': t.patient_id.astype(str), 'eye': t.exam_eye.astype(str).str.strip(), 'grade': num(t.DR_ICDR),
                          'adequate': t.quality.astype(str).str.lower().str.startswith('adequate'),
                          'camera': np.where(t.camera.astype(str).str.upper().str.contains('NIKON'), 'Nikon', 'Canon'),
                          'age': num(t.patient_age), 'female': np.where(num(t.patient_sex) == 2, 1.0, np.where(num(t.patient_sex) == 1, 0.0, np.nan)),
                          'diabetes': yn(t.diabetes), 'dm_time': num(t.diabetes_time_y), 'insulin': yn(t.insuline)})
    else:                 # PhysioNet: sex 0 = female, 1 = male
        d = pd.DataFrame({'person': t.patient.astype(str), 'eye': t.laterality.astype(str).str.strip().str.lower(), 'grade': num(t.final_icdr),
                          'adequate': yn(t.final_quality) == 1, 'camera': 'handheld', 'age': num(t.age),
                          'female': np.where(num(t.sex) == 0, 1.0, np.where(num(t.sex) == 1, 0.0, np.nan)),
                          'diabetes': 1.0, 'dm_time': num(t.dm_time), 'insulin': yn(t.insulin)})
    return d
rows = []
for name in ('brset', 'mbrset'):
    d0 = images(name)
    g = d0[d0.grade.notna() & ~d0.eye.isin(['nan', ''])]
    per = g.groupby('person').agg(photos=('eye', 'size'), codes=('eye', 'nunique'))
    one_code = set(per.index[(per.photos >= 2) & (per.codes == 1)])
    x = g[g.adequate]
    e = x.groupby(['person', 'eye']).agg(grade=('grade', 'max'), low=('grade', 'min'), camera=('camera', 'first')).reset_index()
    e['split'] = (e.grade > 0) & (e.low == 0)
    info = x.groupby('person').agg(age=('age', 'max'), female=('female', 'max'), diabetes=('diabetes', 'max'), dm_time=('dm_time', 'max'), insulin=('insulin', 'max'))
    p = e.groupby('person').agg(hi=('grade', 'max'), lo=('grade', 'min'), split=('split', 'any'), n_eyes=('eye', 'nunique'),
                                camera=('camera', lambda c: c.iloc[0] if c.nunique() == 1 else 'mixed')).join(info)
    two = p.n_eyes == 2
    p['type'] = np.select([two & (p.hi > 0) & (p.lo == 0) & ~p.split, two & (p.hi > 0) & (p.lo == 0) & p.split, two & (p.lo > 0),
                           two & (p.hi == 0) & (p.diabetes == 1), two & (p.hi == 0)],
                          ['clear pair', 'one eye with disagreeing photographs', 'retinopathy in both eyes', 'control (diabetes, no retinopathy)',
                           'no retinopathy, no diabetes recorded'], 'fewer than two graded eyes')
    rows.append((name, 'people in label file', S(d0.person.nunique())))
    rows.append((name, 'people with a graded photograph', S(g.person.nunique())))
    rows.append((name, 'people with two or more graded photographs all under one eye code', S(len(one_code))))
    rows.append((name, 'people with an adequate-quality graded photograph', S(p.shape[0])))
    for k, v in p['type'].value_counts().items(): rows.append((name, f'type: {k}', S(v)))
    for grp in ('clear pair', 'control (diabetes, no retinopathy)'):
        q = p[p['type'] == grp]
        rows.append((name, f'{grp}: n', S(len(q))))
        rows.append((name, f'{grp}: age, mean (SD) [recorded n]', f'{q.age.mean():.1f} ({q.age.std():.1f}) [{S(q.age.notna().sum())}]'))
        rows.append((name, f'{grp}: female, n (%) [recorded n]', f'{S(q.female.sum())} ({100 * q.female.mean():.0f}%) [{S(q.female.notna().sum())}]'))
        rows.append((name, f'{grp}: diabetes duration, median (IQR) [recorded n]', f'{q.dm_time.median():.0f} ({q.dm_time.quantile(.25):.0f} to {q.dm_time.quantile(.75):.0f}) [{S(q.dm_time.notna().sum())}]'))
        rows.append((name, f'{grp}: insulin, n (%) [recorded n]', f'{S(q.insulin.sum())} ({100 * q.insulin.mean():.0f}%) [{S(q.insulin.notna().sum())}]'))
        if name == 'brset':
            for cam, v in q.camera.value_counts().items(): rows.append((name, f'{grp}: camera {cam}', S(v)))
        if grp == 'clear pair':
            for gr, v in q.hi.value_counts().sort_index().items(): rows.append((name, f'clear pair: worse eye ICDR grade {int(gr)}', S(v)))
T = pd.DataFrame(rows, columns=['dataset', 'item', 'value'])
os.makedirs('pf05_outputs', exist_ok=True); T.to_csv('pf05_outputs/pf05_characteristics.csv', index=False)
with pd.option_context('display.max_rows', 300, 'display.width', 200, 'display.max_colwidth', 90): print(T.to_string(index=False))
print('\nAggregates only. Groups of 1 to 9 are shown as <10.')
