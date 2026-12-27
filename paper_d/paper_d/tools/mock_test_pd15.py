"""Runs pd15 on planted data with known answers. argv: empty work folder."""
import sys, pathlib, numpy as np, pandas as pd
W = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(pathlib.Path(__file__).parent)); import make_pd15 as mk
I = W/'input'; I.mkdir(); (W/'working').mkdir(); r = np.random.default_rng(3); ids = [f'{i+1}_{"NGDA"[i % 4]}' for i in range(100)]; rows, di = [], []
true = r.normal(20, 2, 100); SH = {'manual': (0, 0), 'orig': (1.0, .5), 's880': (1.2, .5), 's521': (3.0, 1.5)}
for c, (s, e) in SH.items():
    for j, i in enumerate(ids):
        v = true[j] + s + e*r.normal(); rows.append({'image': i, 'cond': c, 'crop': 2000 if j < 21 else 1278, 'arteriolar_width': v, 'venular_width': v + 1, 'vessel_density': v/300, 'fractal_dimension': 1 + v/100})
        if c != 'manual': di.append({'image': i, 'cond': c, 'dice_artery': .8, 'dice_vein': .8 - .1*(c == 's521'), 'dice_vessel': .9})
pd.DataFrame(rows).sample(frac=1, random_state=1).to_csv(I/'features.csv', index=False); pd.DataFrame(di).to_csv(I/'dice.csv', index=False)
pd.DataFrame({'Name': [f'{i}__{c}.png' for c in ('orig', 's880', 's521') for i in ids], 'Prediction': 0}).to_csv(I/'quality.csv', index=False)
pd.DataFrame({'image name': [i + '.png' for i in ids], 'eye id': 'left', 'disease type': 'x', 'image quality': ['High-quality']*83 + ['Low-quality']*17}).to_excel(I/'metadata.xlsx', index=False)
g = {}; fix = lambda s: s.replace("'/kaggle/input'", repr(str(I))).replace("'/kaggle/working/", "'" + str(W/'working') + '/')
for c in (mk.C1, mk.C2, mk.C3, mk.C4): exec(fix(c), g)
A = g['A'].set_index(['biomarker', 'size']); F = pd.DataFrame(rows).pivot(index='image', columns='cond', values='arteriolar_width')
for c in ('orig', 's880', 's521'):
    q = A.loc[('arteriolar_width', c)]; d = F[c] - F.manual; assert abs(q.difference - d.mean()) < 1e-9 and abs(q.loa_hi - d.mean() - 1.96*d.std()) < 1e-9 and q.difference_lo < SH[c][0] < q.difference_hi
    x = np.stack([F[c], F.manual], 1); k = 100; gm = x.mean(); MSR = 2*((x.mean(1) - gm)**2).sum()/99; MSC = 100*((x.mean(0) - gm)**2).sum(); MSE = ((x - x.mean(1, keepdims=True) - x.mean(0) + gm)**2).sum()/99
    assert abs(q.icc - (MSR - MSE)/(MSR + MSE + 2*(MSC - MSE)/k)) < 1e-9
s = g['S'].set_index(['mask', 'size']); assert s.loc[('vein', 's521'), 'change from original'].startswith('-0.1 '); print('ALL CHECKS PASSED')
