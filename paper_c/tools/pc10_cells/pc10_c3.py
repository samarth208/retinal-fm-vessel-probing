# Cell 3 - experiment C analysis (pre-registration Section 7 + Amendment 4 item 5)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
W = FE.pivot_table(index='uid', columns='kind', values=['Vessel_density', 'Fractal_dimension', 'Average_width'], aggfunc='first')
W.columns = [f'{a}_{b}' for a, b in W.columns]
M['uid'] = M['uid'].astype(str); D = M.set_index('uid').join(W, how='left'); D['centre'] = FE.drop_duplicates('uid').set_index('uid').centre.reindex(D.index)
D['precision'] = D.dice*D.sens/(2*D.sens - D.dice); D['iou'] = D.dice/(2 - D.dice)
comp = np.array(CAL0['pca_components'][0]); pm = np.array(CAL0['pca_mean']); D['rps'] = (D[['a', 'b']].values - pm) @ comp
u = np.array(CAL0['E_logT'], float); u = (u-u.mean())/np.linalg.norm(u-u.mean())
lt = np.log(D[['lin_r', 'lin_g', 'lin_b']].values.astype(float)); D['proj_E'] = (lt - lt.mean(1, keepdims=True)) @ u
if Q is not None:
    Q['uid'] = Q.Name.astype(str).str.replace('.png', '', regex=False); D['m1'] = Q.drop_duplicates('uid').set_index('uid').Prediction.reindex(D.index)
else: D['m1'] = np.nan
print('rows', len(D), '| centre', D.centre.value_counts(dropna=False).to_dict(), '| M1', D.m1.value_counts(dropna=False).to_dict())
bad = D[(D.dice.isna()) | (D.dice == 0) | D.sens.isna()]
print('\n-- NaN or zero Dice / sensitivity rows (FIVES is public) --\n', bad[['category', 'dice', 'sens', 'spec', 'vd_am', 'vd_man', 'L', 'm1']].to_string())
print('\n-- segmentation agreement by category (mean, SD) --\n', D.groupby('category')[['dice', 'sens', 'spec', 'precision', 'iou']].agg(['mean', 'std']).round(4).to_string())
print('overall mean:', D[['dice', 'sens', 'spec', 'precision', 'iou']].mean().round(4).to_dict(), '| median:', D[['dice', 'sens', 'spec', 'precision', 'iou']].median().round(4).to_dict())
sdB = float(CAL0['rps_sd']); sdF = float(D.rps.std())
print(f'\nconfirmatory check (pre-registered): SD of RPS in FIVES {sdF:.2f} vs 0.5 x BRSET SD {0.5*sdB:.2f} ->', 'CONFIRMATORY' if sdF >= 0.5*sdB else 'EXPLORATORY')
print('RPS by category (mean, SD):', D.groupby('category').rps.agg(['mean', 'std']).round(2).to_dict())
print('L* by category (mean, SD):', D.groupby('category').L.agg(['mean', 'std']).round(2).to_dict(), '| proj_E:', D.groupby('category').proj_E.agg(['mean', 'std']).round(3).to_dict())
FEAT = {'vessel_density': 'Vessel_density', 'fractal_dimension': 'Fractal_dimension', 'mean_width': 'Average_width'}
for k, c in FEAT.items(): D[f'err_{k}'] = D[f'{c}_am'] - D[f'{c}_man']; D[f'mean_{k}'] = (D[f'{c}_am'] + D[f'{c}_man'])/2
N = len(D); rng = np.random.default_rng(11); REPS = [rng.integers(0, N, N) for _ in range(2000)]
def ols(X, y):
    ok = ~np.isnan(X).any(1) & ~np.isnan(y); return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
BA = []
for k, c in FEAT.items():
    e, mn = D[f'err_{k}'].values, D[f'mean_{k}'].values; ok = ~np.isnan(e) & ~np.isnan(mn); e, mn = e[ok], mn[ok]; n = len(e)
    bias, sd = e.mean(), e.std(ddof=1); sl = ols(np.c_[np.ones(n), mn], e)[1]; r2 = np.random.default_rng(11); bb = []
    for _ in range(2000):
        j = r2.integers(0, n, n); bb.append((e[j].mean(), ols(np.c_[np.ones(n), mn[j]], e[j])[1]))
    bb = np.array(bb); mr = MARG[k]['m_rep']; a_, m_ = D[f'{c}_am'], D[f'{c}_man']; both = a_.notna() & m_.notna()
    BA.append({'feature': k, 'n': n, 'automorph_mean': float(a_.mean()), 'manual_mean': float(m_.mean()), 'bias': bias, 'bias_lo': np.percentile(bb[:, 0], 2.5), 'bias_hi': np.percentile(bb[:, 0], 97.5),
               'loa_lo': bias - 1.96*sd, 'loa_hi': bias + 1.96*sd, 'prop_slope': sl, 'slope_lo': np.percentile(bb[:, 1], 2.5), 'slope_hi': np.percentile(bb[:, 1], 97.5),
               'bias_in_brset_m_rep': bias/mr, 'pearson_r': float(np.corrcoef(a_[both], m_[both])[0, 1])})
BA = pd.DataFrame(BA); print('\n===== Bland-Altman (AutoMorph minus manual; AutoMorph M3 code on both maps; image bootstrap 95% CI) =====\n', BA.round(5).to_string(index=False))
print('\nerror by category (mean):\n', D.groupby('category')[[f'err_{k}' for k in FEAT]].mean().round(5).to_string())
cats = pd.get_dummies(D.category, drop_first=True).astype(float).values; REG = []
for yname in [f'err_{k}' for k in FEAT] + ['dice', 'sens', 'precision']:
    y = D[yname].values.astype(float)
    for xn in ['rps', 'L', 'proj_E']:
        x = D[xn].values.astype(float); sx = np.nanstd(x); X = np.c_[np.ones(N), x/sx, cats]
        b = ols(X, y)[1]; bs = np.array([ols(X[j], y[j])[1] for j in REPS]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        ok = ~np.isnan(x) & ~np.isnan(y)
        REG.append({'outcome': yname, 'appearance': xn, 'beta_per_SD_adj_category': b, 'lo': lo, 'hi': hi, 'ci_excl_0': bool(lo > 0 or hi < 0),
                    'beta_per_SD_unadjusted': ols(np.c_[np.ones(N), x/sx], y)[1], 'spearman': pd.Series(x[ok]).corr(pd.Series(y[ok]), method='spearman'), 'sd_x_fives': sx})
REG = pd.DataFrame(REG); print('\n===== error / agreement on appearance (per SD within FIVES), adjusted for disease category =====\n', REG.round(5).to_string(index=False))
keep = (D.m1 != 2).values; S2 = []
for yname in [f'err_{k}' for k in FEAT]:
    for xn in ['rps', 'L', 'proj_E']:
        x = D[xn].values.astype(float); sx = np.nanstd(x); X = np.c_[np.ones(N), x/sx, cats][keep]; y = D[yname].values.astype(float)[keep]
        S2.append({'outcome': yname, 'appearance': xn, 'beta_per_SD_adj': ols(X, y)[1], 'n': int(keep.sum())})
print('\nsensitivity: M1 reject-graded images excluded\n', pd.DataFrame(S2).round(5).to_string(index=False))
vd2, fd2 = (D.vd_am - D.vd_man), (D.fd_am - D.fd_man)
print('\nPC03 in-notebook FOV metrics (secondary): mean error VD', round(float(vd2.mean()), 5), '| FD', round(float(fd2.mean()), 5),
      '| Pearson r with the M3 errors: VD', round(float(vd2.corr(D.err_vessel_density)), 3), 'FD', round(float(fd2.corr(D.err_fractal_dimension)), 3))
D.to_csv(OUT+'/fives_c_per_image.csv'); BA.to_csv(OUT+'/c_bland_altman.csv', index=False); REG.to_csv(OUT+'/c_regressions.csv', index=False)
shutil.rmtree(AM, ignore_errors=True); print('TOTAL minutes', round((time.time()-T0)/60, 1))
