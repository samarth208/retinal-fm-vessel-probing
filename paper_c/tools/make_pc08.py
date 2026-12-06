"""Builds notebooks/pc08_g_analysis_cpu.ipynb: experiment G (pre-registration Section 8, Amendment 4 item 4).
1. Sensitivity model from experiment B: per target, OLS of delta (copy minus P0) on dL* and dproj_E (change in background lightness and in the
   chromatic projection on E, measured on the same P0 background pixels) over E05, E10, E15, EG, EH, LY, MR, with NE included as the noise-only
   reference (it anchors the intercept, which absorbs non-colour pipeline effects).
2. Colour-bias estimate for each of the 2,425 originals: b_L x (L* - median) + b_P x (proj_E - median), from PC07 colour statistics.
3. Associations: OLS of each target on age (per 10 y), female sex, diabetes, any DR, hypertension, camera (Nikon), with and without subtracting the bias.
   Patient-clustered bootstrap (2,000, seed 11) that re-estimates the sensitivities in every replicate (B images are a subset of the originals),
   so the change in each coefficient carries the uncertainty of the sensitivity model.
4. Lowest vs highest RPS tertile (pre-registered) and L* tertile (secondary): observed difference and the part predicted by the bias.
5. Supporting analysis A (descriptive): each target on RPS, L* or proj_E (per between-image SD), adjusted for age, sex, diabetes, camera.
Only aggregates are printed or written; per-image tables stay on Kaggle (BRSET DUA). Reuses PC07 cell 1 (= PC01 cell 1) verbatim."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc07 = json.load(open(ROOT/'notebooks'/'pc07_g_colour_cpu.ipynb'))
s07 = [''.join(c['source']) for c in pc07['cells'] if c['cell_type'] == 'code']
c1 = s07[0].replace("OUT = WORK/'pc07_outputs'", "OUT = WORK/'pc08_outputs'"); assert c1 != s07[0]
CELL2 = r'''# Cell 2 - experiment G analysis (aggregates only)
INP = '/kaggle/input'; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def gl(pat):
    r = sorted(glob.glob(f'{INP}/**/{pat}', recursive=True)); print(pat, len(r), r); return r
PC1 = pathlib.Path(gl('pc01_outputs')[0]); CAL0 = json.load(open(PC1/'calibration.json'))
P4 = gl('pc04_outputs'); P6 = pathlib.Path(gl('pc06_outputs')[0]); P7 = pathlib.Path(gl('pc07_outputs')[0])
assert len(P4) == 2
uE = np.array(CAL0['E_logT'], float); uE = (uE - uE.mean())/np.linalg.norm(uE - uE.mean())
def projE(df):
    lt = np.log(df[['lin_r','lin_g','lin_b']].values.astype(float)); return (lt - lt.mean(1, keepdims=True)) @ uE
PRIMK = list(PRIM); SENS_CONDS = ['E05','E10','E15','EG','EH','LY','MR','NE']
# --- appearance change of every recoloured copy (P0 background pixels for every copy) ---
c0 = pd.read_csv(PC1/'colour_stats.csv'); c0 = c0[(c0.cond == 'P0') & c0['L'].notna()].drop_duplicates('image_id').set_index('image_id'); c0['pE'] = projE(c0)
cc = pd.concat([pd.read_csv(pathlib.Path(p)/'colour_stats.csv') for p in P4], ignore_index=True)
cc = cc[cc['L'].notna() & cc.cond.isin(SENS_CONDS) & cc.image_id.isin(c0.index)].drop_duplicates(['image_id','cond']).copy(); cc['pE'] = projE(cc)
cc['dL'] = cc.L.values - c0.loc[cc.image_id, 'L'].values; cc['dP'] = cc.pE.values - c0.loc[cc.image_id, 'pE'].values
print('copies with colour stats', len(cc), '| images', cc.image_id.nunique())
print('median appearance change by condition:\n', cc.groupby('cond')[['dL','dP']].median().round(4).T.to_string())
# --- feature deltas (bounded as in the primary experiment-B analysis) ---
f = pd.read_csv(P6/'ALL_Macular_Features.csv'); f['image_id'] = f.Name.map(lambda n: stem(n).split('__')[0]); f['cond'] = f.Name.map(lambda n: stem(n).split('__')[1]); f = f.drop_duplicates(['image_id','cond'])
def bnd(v, k):
    lo, hi = MARG[k]['bounds']; v = pd.to_numeric(v, errors='coerce').replace(-1, np.nan); return v.where((v >= lo) & (v <= hi))
D = cc[['image_id','cond','dL','dP']].copy()
for k, c in PRIM.items():
    w = f.pivot(index='image_id', columns='cond', values=c).apply(lambda s: bnd(s, k))
    D[k] = [w.at[i, cnd] - w.at[i, 'P0'] if (i in w.index and cnd in w.columns and 'P0' in w.columns) else np.nan for i, cnd in zip(D.image_id, D.cond)]
D['patient_id'] = D.image_id.map(ana.set_index('image_id')['patient_id'])
print('sensitivity rows', len(D), '| non-missing deltas:', {k: int(D[k].notna().sum()) for k in PRIMK})
# --- originals: colour (PC07) and features (Paper B), covariates ---
G = pd.read_csv(P7/'g_colour.csv').drop_duplicates('image_id').set_index('image_id').reindex(ana.image_id)
print('originals with colour', int(G['L'].notna().sum()), 'of', len(G))
Y = pd.DataFrame({k: bnd(Yo[k], k).values for k in PRIMK}, index=ana.image_id)
lab = labels.set_index('image_id'); ids = ana.image_id
def col(name): return ids.map(lab[name]) if name in lab.columns else pd.Series(np.nan, index=ids.index)
X = pd.DataFrame(index=ids)
X['age10'] = pd.to_numeric(col('patient_age'), errors='coerce').values/10
sx = pd.to_numeric(col('patient_sex'), errors='coerce'); print('patient_sex codes (BRSET: 1 male, 2 female):', sx.value_counts(dropna=False).to_dict())
X['female'] = np.where(sx.isna(), np.nan, (sx == 2).astype(float))
dbr = col('diabetes').astype(str).str.strip().str.lower(); print('diabetes raw values:', dbr.value_counts(dropna=False).head(8).to_dict())
X['diabetes'] = dbr.map(lambda s: 1.0 if s in ('yes','1','1.0','true','sim') else (0.0 if s in ('no','0','0.0','false','nao','não') else np.nan)).values
if 'diabetic_retinopathy' in lab.columns: dr = pd.to_numeric(col('diabetic_retinopathy'), errors='coerce'); src = 'diabetic_retinopathy'
else: dr = (pd.to_numeric(col('DR_ICDR'), errors='coerce') > 0).where(pd.to_numeric(col('DR_ICDR'), errors='coerce').notna()); src = 'DR_ICDR > 0'
X['any_dr'] = dr.astype(float).values; print('any DR from', src, ':', pd.Series(X['any_dr']).value_counts(dropna=False).to_dict())
cm = col('comorbidities'); cms = cm.astype(str).str.strip()
X['hypertension'] = np.where(cm.isna() | cms.isin(['', 'nan', 'None']), np.nan, cms.str.lower().str.contains('hypertension').astype(float))
print('comorbidities: top values', cms.value_counts().head(8).to_dict()); print('hypertension coded:', pd.Series(X['hypertension']).value_counts(dropna=False).to_dict())
X['nikon'] = ana.camera.astype(str).str.upper().str.contains('NIKON').astype(float).values
COV = ['age10','female','diabetes','any_dr','hypertension','nikon']
for cv in COV:
    if pd.Series(X[cv]).nunique(dropna=True) < 2: print('covariate', cv, 'has one level only -> dropped'); COV = [c for c in COV if c != cv]
print('covariates used', COV, '| complete-case originals', int(X[COV].notna().all(1).sum()), 'of', len(X))
medL, medP = float(G['L'].median()), float(G['proj_E'].median()); sdL, sdP, sdR = float(G['L'].std()), float(G['proj_E'].std()), float(G['rps'].std())
xL = (G['L'] - medL).values; xP = (G['proj_E'] - medP).values
# --- bootstrap machinery: one patient-cluster resample per replicate, used for both the sensitivity model and the associations ---
pid_o = ana.patient_id.values; up = np.unique(pid_o); rng = np.random.default_rng(11); B_N = 2000
W_REPS = [pd.Series(rng.choice(up, len(up))).value_counts() for _ in range(B_N)]
def wls(Xm, y, w):
    ok = ~np.isnan(Xm).any(1) & ~np.isnan(y) & (w > 0)
    sw = np.sqrt(w[ok]); return np.linalg.lstsq(Xm[ok]*sw[:, None], y[ok]*sw, rcond=None)[0]
def sens_fit(k, wser):
    w = D.patient_id.map(wser).fillna(0).values.astype(float)
    return wls(np.c_[np.ones(len(D)), D.dL.values, D.dP.values], D[k].values.astype(float), w)
XA = np.c_[np.ones(len(X)), X[COV].values.astype(float)]
def assoc(y, wser):
    w = ana.patient_id.map(wser).fillna(0).values.astype(float); return wls(XA, y, w)
ones = pd.Series(1, index=up)
SENS, ASSOC, TERT = [], [], []
tR = pd.qcut(G['rps'], 3, labels=False).values; tL = pd.qcut(G['L'], 3, labels=False).values
print('camera share Nikon by RPS tertile', [round(float(X.nikon.values[tR == t].mean()), 3) for t in range(3)], '| by L* tertile', [round(float(X.nikon.values[tL == t].mean()), 3) for t in range(3)])
def tert(y, bias, t, w):
    lo, hi = (t == 0) & (w > 0), (t == 2) & (w > 0); o = ~np.isnan(y)
    m = lambda a, s: np.average(a[s & o], weights=w[s & o]); return m(y, hi) - m(y, lo), m(bias, hi) - m(bias, lo)
for k in PRIMK:
    y = Y[k].values.astype(float); s_hat = sens_fit(k, ones); bias = s_hat[1]*xL + s_hat[2]*xP
    b_raw = assoc(y, ones); b_cor = assoc(y - bias, ones)
    w1 = ana.patient_id.map(ones).values.astype(float); tr0 = [tert(y, bias, t, w1) for t in (tR, tL)]
    bs_s, bs_r, bs_c, bs_t = [], [], [], []
    for ws in W_REPS:
        s = sens_fit(k, ws); bb = s[1]*xL + s[2]*xP; bs_s.append(s)
        bs_r.append(assoc(y, ws)); bs_c.append(assoc(y - bb, ws))
        w = ana.patient_id.map(ws).fillna(0).values.astype(float); bs_t.append([v for t in (tR, tL) for v in tert(y, bb, t, w)])
    bs_s, bs_r, bs_c, bs_t = map(np.array, (bs_s, bs_r, bs_c, bs_t))
    ci = lambda a: np.nanpercentile(a, [2.5, 97.5], axis=0)
    # sensitivity model fit quality: observed vs predicted mean delta per condition
    pr = s_hat[0] + s_hat[1]*D.dL + s_hat[2]*D.dP; okr = D[k].notna(); r2 = 1 - np.sum((D[k][okr]-pr[okr])**2)/np.sum((D[k][okr]-D[k][okr].mean())**2)
    cal = D[okr].assign(pred=pr[okr]).groupby('cond')[[k, 'pred']].mean()
    sl, sp = ci(bs_s)[:, 1], ci(bs_s)[:, 2]; mr, sdb = MARG[k]['m_rep'], MARG[k]['sd_between']
    SENS.append({'target': k, 'n_rows': int(okr.sum()), 'intercept': s_hat[0], 'b_L_per_unit': s_hat[1], 'b_L_lo': sl[0], 'b_L_hi': sl[1], 'b_P_per_unit': s_hat[2], 'b_P_lo': sp[0], 'b_P_hi': sp[1], 'R2': r2,
                 'b_L_per_SD_L_in_m_rep': s_hat[1]*sdL/mr, 'b_P_per_SD_P_in_m_rep': s_hat[2]*sdP/mr, 'bias_SD_over_sd_between': float(np.nanstd(bias))/sdb,
                 'max_abs_cond_misfit_in_m_rep': float((cal[k]-cal['pred']).abs().max())/mr})
    print(f'\n--- {k}: observed vs predicted mean delta by condition (sensitivity model) ---\n', cal.round(5).T.to_string())
    lr, lc, ld = ci(bs_r), ci(bs_c), ci(bs_c - bs_r)
    for j, cv in enumerate(['intercept'] + COV):
        if j == 0: continue
        ASSOC.append({'target': k, 'covariate': cv, 'beta_raw': b_raw[j], 'raw_lo': lr[0, j], 'raw_hi': lr[1, j], 'beta_corrected': b_cor[j], 'cor_lo': lc[0, j], 'cor_hi': lc[1, j],
                      'delta_beta': b_cor[j]-b_raw[j], 'dbeta_lo': ld[0, j], 'dbeta_hi': ld[1, j], 'delta_pct_of_raw': 100*(b_cor[j]-b_raw[j])/abs(b_raw[j]) if b_raw[j] != 0 else np.nan,
                      'delta_beta_in_m_rep': (b_cor[j]-b_raw[j])/mr, 'raw_ci_excl_0': bool(lr[0, j] > 0 or lr[1, j] < 0), 'cor_ci_excl_0': bool(lc[0, j] > 0 or lc[1, j] < 0)})
    tc = ci(bs_t)
    for i, nm in enumerate(['RPS tertile (pre-registered)', 'L* tertile (secondary)']):
        obs, prd = tr0[i]; TERT.append({'target': k, 'grouping': nm, 'observed_high_minus_low': obs, 'obs_lo': tc[0, 2*i], 'obs_hi': tc[1, 2*i], 'predicted_by_bias': prd, 'pred_lo': tc[0, 2*i+1], 'pred_hi': tc[1, 2*i+1],
                                        'share_predicted': prd/obs if obs != 0 else np.nan, 'observed_in_sd_between': obs/sdb, 'predicted_in_sd_between': prd/sdb})
    print(k, 'done', round((time.time()-T_START)/60, 1), 'min', flush=True)
S = pd.DataFrame(SENS); A = pd.DataFrame(ASSOC); T = pd.DataFrame(TERT)
print('\n===== G1 sensitivity model (delta on dL*, dproj_E; NE included; 95% CI patient-clustered bootstrap) =====\n', S.round(5).to_string(index=False))
print('range check: share of originals with |L* - median| <= max |dL| in B', round(float(np.mean(np.abs(xL) <= cc.dL.abs().max())), 3), '| |proj_E - median| <= max |dP|', round(float(np.mean(np.abs(xP) <= cc.dP.abs().max())), 3),
      '| SD L*', round(sdL, 2), 'SD proj_E', round(sdP, 4), 'SD RPS', round(sdR, 2))
print('\n===== G2 associations with and without the colour-bias estimate (age per 10 y; complete cases) =====\n', A.round(4).to_string(index=False))
print('\nconclusion changes (CI excluding 0 differs raw vs corrected):', A[A.raw_ci_excl_0 != A.cor_ci_excl_0][['target','covariate','beta_raw','beta_corrected']].round(4).to_string(index=False) if (A.raw_ci_excl_0 != A.cor_ci_excl_0).any() else 'none')
print('\n===== G3 two-population comparison (high minus low tertile) =====\n', T.round(4).to_string(index=False))
# --- supporting analysis A (descriptive): target on appearance variable (per between-image SD), adjusted for age, sex, diabetes, camera ---
CA = [c for c in ['age10','female','diabetes','nikon'] if c in COV]; SUP = []
for k in PRIMK:
    y = Y[k].values.astype(float)
    for nm, x in [('RPS', (G['rps'].values - G['rps'].median())/sdR), ('L*', xL/sdL), ('proj_E', xP/sdP)]:
        Xm = np.c_[np.ones(len(X)), x, X[CA].values.astype(float)]
        b = wls(Xm, y, ana.patient_id.map(ones).values.astype(float))[1]
        bb = np.array([wls(Xm, y, ana.patient_id.map(ws).fillna(0).values.astype(float))[1] for ws in W_REPS[:1000]])
        lo, hi = np.nanpercentile(bb, [2.5, 97.5]); SUP.append({'target': k, 'appearance': nm, 'beta_per_SD': b, 'lo': lo, 'hi': hi, 'beta_in_sd_between': b/MARG[k]['sd_between']})
SA = pd.DataFrame(SUP); print('\n===== Supporting A (descriptive; 1,000 bootstrap replicates) =====\n', SA.round(5).to_string(index=False))
for nm, df in [('g_sensitivity', S), ('g_associations', A), ('g_tertiles', T), ('g_support_A', SA)]: df.to_csv(OUT/f'{nm}.csv', index=False)
print('TOTAL minutes', round((time.time()-T_START)/60, 1))'''
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC08 - Paper C experiment G: does the colour sensitivity change clinical associations? (CPU)
Inputs: as PC07 (BRSET, brset-baseline, Paper B feature outputs) plus pc01, pc04 shard 0/1, pc06 and pc07 outputs.
Pre-registration Section 8 with Amendment 4 item 4. Aggregates only; per-image values stay on Kaggle (BRSET DUA).""")
code(c1); code(CELL2)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc08_g_analysis_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
