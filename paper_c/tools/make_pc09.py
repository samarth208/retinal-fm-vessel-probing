"""Builds notebooks/pc09_g_transfer_cpu.ipynb: POST HOC transfer-adjusted sensitivity analysis for experiment G (motivated by the PC08
transfer check: the experimental lightness sensitivity over-predicts the natural cross-sectional lightness association by 5-25x).
Model (per primary target, per bootstrap replicate):
  Y_adj(lambda) = Y - B_hue - lambda * B_light,  B_hue = b_P (proj_E - median),  B_light = b_L (L* - median),
  with b_L, b_P re-estimated in every replicate exactly as in PC08 (same seed, same patient resamples).
Because the association model is OLS on the same complete cases, beta(lambda) = beta(Y) - beta(B_hue) - lambda * beta(B_light):
exactly linear (hence monotone) in lambda, so every lambda is obtained from three fits per replicate, with paired CIs.
Scenarios: no correction; hue-only (lambda 0); 0.04, 0.10, 0.20; full transfer (lambda 1, = PC08 pre-registered, reproduced as a check);
grid 0..1 by 0.01 (csv); and a biomarker-specific empirical lambda estimated in every replicate as
  lambda_k = beta_L_obs / b_L, where beta_L_obs = coefficient of (L* - median) in OLS of Y on (L* - median), (proj_E - median), age, sex,
  diabetes, camera (the supporting-analysis-A covariates), clipped to [0, 1]. This treats the whole adjusted cross-sectional lightness
  association as artefact (an assumption, stated).
Also: tertile comparisons (RPS pre-registered, L* secondary) under the same scenarios. Aggregates only."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
s08 = (ROOT/'tools'/'make_pc08.py').read_text()
cell2_08 = s08[s08.index("CELL2 = r'''")+len("CELL2 = r'''"):s08.index("'''\ncells = []")]
setup = cell2_08[:cell2_08.index("SENS, ASSOC, TERT = [], [], []")]
setup = setup.replace("# Cell 2 - experiment G analysis (aggregates only)", "# Cell 2 - POST HOC transfer-adjusted sensitivity analysis for experiment G (setup identical to PC08)")
NEW = r'''
LAMS = [0.0, 0.04, 0.10, 0.20, 1.0]; GRID = np.round(np.arange(0, 1.0001, 0.01), 2)
CA = [c for c in ['age10','female','diabetes','nikon'] if c in COV]
XE = np.c_[np.ones(len(X)), xL, xP, X[CA].values.astype(float)]
tR = pd.qcut(G['rps'], 3, labels=False).values; tL = pd.qcut(G['L'], 3, labels=False).values
def tdiff(v, t, w, o):
    lo, hi = (t == 0) & (w > 0) & o, (t == 2) & (w > 0) & o
    return np.average(v[hi], weights=w[hi]) - np.average(v[lo], weights=w[lo])
SC, GR, LE, TT = [], [], [], []
for k in PRIMK:
    y = Y[k].values.astype(float); o = ~np.isnan(y); mk = lambda b: np.where(o, b, np.nan)
    mr, sdb = MARG[k]['m_rep'], MARG[k]['sd_between']
    reps = []
    for ws in [ones] + W_REPS:
        s = sens_fit(k, ws); Bh, Bl = s[2]*xP, s[1]*xL
        br, bh, bl = assoc(y, ws), assoc(mk(Bh), ws), assoc(mk(Bl), ws)
        w = ana.patient_id.map(ws).fillna(0).values.astype(float)
        bo = wls(XE, y, w)[1]; lam = float(np.clip(bo/s[1], 0, 1)) if s[1] != 0 else np.nan
        tt = [tdiff(v, t, w, o) for t in (tR, tL) for v in (y, Bh, Bl)]
        reps.append((br, bh, bl, lam, bo/s[1] if s[1] != 0 else np.nan, tt))
    br0, bh0, bl0, lam0, lamraw0, tt0 = reps[0]; R_ = reps[1:]
    BR = np.array([r[0] for r in R_]); BH = np.array([r[1] for r in R_]); BL = np.array([r[2] for r in R_]); LM = np.array([r[3] for r in R_]); TTb = np.array([r[5] for r in R_])
    ci = lambda a: np.nanpercentile(a, [2.5, 97.5], axis=0)
    LE.append({'target': k, 'lambda_emp_unclipped': lamraw0, 'lambda_emp': lam0, 'lambda_lo': ci(LM)[0], 'lambda_hi': ci(LM)[1], 'share_reps_clipped_at_0': float(np.mean(np.array([r[4] for r in R_]) < 0))})
    for j, cv in enumerate(['intercept'] + COV):
        if j == 0: continue
        def row(name, lam_pt, lam_bs):
            b = br0[j] - bh0[j] - lam_pt*bl0[j]; bb = BR[:, j] - BH[:, j] - lam_bs*BL[:, j]; d = bb - BR[:, j]; c1, c2 = ci(bb), ci(d)
            return {'target': k, 'covariate': cv, 'scenario': name, 'lambda': lam_pt, 'beta': b, 'lo': c1[0], 'hi': c1[1], 'change': b - br0[j], 'change_lo': c2[0], 'change_hi': c2[1],
                    'change_pct_of_raw': 100*(b - br0[j])/abs(br0[j]) if br0[j] != 0 else np.nan, 'change_in_m_rep': (b - br0[j])/mr, 'ci_excl_0': bool(c1[0] > 0 or c1[1] < 0)}
        r0 = {'target': k, 'covariate': cv, 'scenario': 'no correction', 'lambda': np.nan, 'beta': br0[j], 'lo': ci(BR[:, j])[0], 'hi': ci(BR[:, j])[1], 'change': 0.0, 'change_lo': 0.0, 'change_hi': 0.0,
              'change_pct_of_raw': 0.0, 'change_in_m_rep': 0.0, 'ci_excl_0': bool(ci(BR[:, j])[0] > 0 or ci(BR[:, j])[1] < 0)}
        SC.append(r0)
        for lam in LAMS: SC.append(row({0.0: 'hue only', 1.0: 'full transfer (pre-registered)'}.get(lam, f'partial transfer {lam:.2f}'), lam, lam))
        SC.append(row('empirical biomarker-specific lambda', lam0, LM))
        for lam in GRID:
            rr = row('grid', lam, lam); GR.append({kk: rr[kk] for kk in ['target','covariate','lambda','beta','lo','hi','change','change_lo','change_hi']})
    for i, nm in enumerate(['RPS tertile (pre-registered)', 'L* tertile (secondary)']):
        oy, oh, ol = tt0[3*i:3*i+3]; Ty, Th, Tl = TTb[:, 3*i], TTb[:, 3*i+1], TTb[:, 3*i+2]
        for name, lp, lb in [('no correction', None, None), ('hue only', 0.0, 0.0), ('partial 0.04', 0.04, 0.04), ('partial 0.10', 0.10, 0.10), ('partial 0.20', 0.20, 0.20), ('full transfer', 1.0, 1.0), ('empirical lambda', lam0, LM)]:
            if lp is None: v, vb = oy, Ty
            else: v, vb = oy - oh - lp*ol, Ty - Th - lb*Tl
            c = ci(vb); TT.append({'target': k, 'grouping': nm, 'scenario': name, 'adjusted_high_minus_low': v, 'lo': c[0], 'hi': c[1], 'in_sd_between': v/sdb})
    print(k, 'done', round((time.time()-T_START)/60, 1), 'min', flush=True)
S = pd.DataFrame(SC); GRD = pd.DataFrame(GR); L_ = pd.DataFrame(LE); T_ = pd.DataFrame(TT)
pd.set_option('display.width', 250)
print('\n===== empirical biomarker-specific lightness transfer (lambda = observed adjusted L* slope / experimental b_L; clipped to [0, 1]; 95% CI) =====\n', L_.round(4).to_string(index=False))
print('\n===== scenarios (POST HOC except full transfer = pre-registered PC08) =====\n', S.round(4).to_string(index=False))
chk = S[S.scenario == 'full transfer (pre-registered)'][['target','covariate','beta','lo','hi']]
print('\nreproduction check: full-transfer betas should equal PC08 beta_corrected:\n', chk.round(4).to_string(index=False))
print('\nconclusion status (CI excludes 0) by scenario, A/V widths:\n', S[S.target.isin(['arteriolar_width','venular_width'])].pivot_table(index=['target','covariate'], columns='scenario', values='ci_excl_0', aggfunc='first').to_string())
print('\ngrid (age and camera, A/V widths; lambda step 0.05):\n', GRD[GRD.target.isin(['arteriolar_width','venular_width']) & GRD.covariate.isin(['age10','nikon']) & np.isclose((GRD['lambda']*100) % 5, 0)].round(4).to_string(index=False))
print('\n===== tertile comparisons by scenario =====\n', T_.round(4).to_string(index=False))
for nm, df in [('g_transfer_scenarios', S), ('g_transfer_grid', GRD), ('g_transfer_lambda', L_), ('g_transfer_tertiles', T_)]: df.to_csv(OUT/f'{nm}.csv', index=False)
print('TOTAL minutes', round((time.time()-T_START)/60, 1))'''
CELL2 = setup + NEW
pc08 = json.load(open(ROOT/'notebooks'/'pc08_g_analysis_cpu.ipynb'))
c1 = ''.join(pc08['cells'][1]['source']).replace("OUT = WORK/'pc08_outputs'", "OUT = WORK/'pc09_outputs'"); assert 'pc09_outputs' in c1
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# PC09 - Paper C experiment G: POST HOC transfer-adjusted sensitivity analysis (CPU)\nMotivated by the PC08 transfer check. Inputs identical to PC08. The pre-registered full-transfer estimates are reproduced (lambda = 1) and kept; all other scenarios are post hoc. Aggregates only."},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c1},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": CELL2}]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc09_g_transfer_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
