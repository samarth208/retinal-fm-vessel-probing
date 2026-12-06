# PC10b - fix of the PC10 M1-exclusion sensitivity analysis (PC10 matched M1 grades on the full path in Name, so no grade matched).
# Same regressions and bootstrap as PC10 cell 3, on images not graded reject (M1 grade 2) by AutoMorph; grades matched on the file stem.
import os, glob, json, numpy as np, pandas as pd
INP = '/kaggle/input'; OUT = '/kaggle/working/pc10b_outputs'; os.makedirs(OUT, exist_ok=True); pd.set_option('display.width', 250)
P10 = sorted(glob.glob(f'{INP}/**/pc10_outputs', recursive=True))[0]; P3 = sorted(glob.glob(f'{INP}/**/pc03_outputs', recursive=True))[0]
D = pd.read_csv(P10+'/fives_c_per_image.csv', index_col=0)
Q = pd.concat([pd.read_csv(p) for p in glob.glob(P3+'/chunk*/*.csv') if os.path.basename(p) != 'crop_info.csv' and 'Prediction' in pd.read_csv(p, nrows=1).columns], ignore_index=True)
Q['uid'] = Q.Name.astype(str).map(lambda n: os.path.basename(n).rsplit('.', 1)[0])
D['m1'] = Q.drop_duplicates('uid').set_index('uid').Prediction.reindex(D.index)
print('images', len(D), '| M1 matched', int(D.m1.notna().sum()), '| grades', D.m1.value_counts(dropna=False).to_dict())
print('M1 grade by category:\n', pd.crosstab(D.category, D.m1).to_string())
t = pd.qcut(D.rps, 3, labels=['low', 'mid', 'high']); print('M1 reject share by RPS tertile (descriptive):', D.groupby(t, observed=True).m1.apply(lambda s: round(float((s == 2).mean()), 3)).to_dict())
print('Dice by M1 grade (mean):', D.groupby('m1').dice.mean().round(4).to_dict())
K = D[D.m1 != 2].copy(); N = len(K); cats = pd.get_dummies(K.category, drop_first=True).astype(float).values
rng = np.random.default_rng(11); REPS = [rng.integers(0, N, N) for _ in range(2000)]
def ols(X, y):
    ok = ~np.isnan(X).any(1) & ~np.isnan(y); return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
R = []
for yname in ['err_vessel_density', 'err_fractal_dimension', 'err_mean_width', 'dice', 'sens', 'precision']:
    y = K[yname].values.astype(float)
    for xn in ['rps', 'L', 'proj_E']:
        x = K[xn].values.astype(float); sx = float(D[xn].std(ddof=0)); X = np.c_[np.ones(N), x/sx, cats]
        b = ols(X, y)[1]; bs = np.array([ols(X[j], y[j])[1] for j in REPS]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        R.append({'outcome': yname, 'appearance': xn, 'n': int((~np.isnan(y)).sum()), 'beta_per_SD_adj_category': b, 'lo': lo, 'hi': hi, 'ci_excl_0': bool(lo > 0 or hi < 0)})
R = pd.DataFrame(R); print('\n===== M1 reject-graded images excluded (per SD of the full-FIVES appearance variable, as in PC10) =====\n', R.round(5).to_string(index=False))
for k in ['vessel_density', 'fractal_dimension', 'mean_width']:
    e = K[f'err_{k}'].dropna(); print(f'Bland-Altman bias without rejects, {k}: {e.mean():.5f} (n {len(e)}), LoA [{e.mean()-1.96*e.std():.5f}, {e.mean()+1.96*e.std():.5f}]')
R.to_csv(OUT+'/c_regressions_no_reject.csv', index=False); print('done')
