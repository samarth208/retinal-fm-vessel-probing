"""Builds notebooks/pc14_fig5_fives_cpu.ipynb (Figure 5, experiment C, CPU). Plan logged before running (experiment log, 2026-12-07).
Uses only FIVES-derived outputs (CC BY 4.0): pc10_outputs/fives_c_per_image.csv and the AutoMorph M1 grades in pc03_outputs. No BRSET data.
Cell 1: load; M1 grades matched on file stems exactly as PC11 cell 4; built-in checks that reproduce logged numbers:
  PC10 Bland-Altman for vessel density (n 796, bias -0.01965, limits -0.03320 and -0.00610, proportional slope 0.13837),
  PC10 vessel-density error per SD of RPS adjusted for category (-0.00133 [-0.00195, -0.00075]),
  PC11 rejects 163 of 800, reject counts by category x RPS tertile, category-standardised reject probability 0.108 / 0.100 / 0.385.
Cell 2: Figure 5 (a) Bland-Altman for vessel density coloured by RPS, reject-graded images as open circles; (b) vessel-density error
  against RPS (per SD within FIVES) by disease category with per-category least-squares lines; (c) share graded reject by RPS tertile
  within category (Wilson 95% CI, counts printed) and the category-standardised shares (image bootstrap 95% CI, PC11 code and seed).
  Saved as pc14_outputs/fig5_experiment_C.png (300 dpi) and .pdf. Plotted values are printed."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

C1 = r'''# Cell 1 - load FIVES per-image outputs (PC10) and AutoMorph M1 grades (PC03); reproduce logged numbers
import os, glob, json, time, pathlib
import numpy as np, pandas as pd
T_START = time.time(); INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working/pc14_outputs'); OUT.mkdir(parents=True, exist_ok=True)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def gl(pat):
    r = sorted(glob.glob(f'{INP}/**/{pat}', recursive=True)); print(pat, len(r), r[:3]); return r
P10 = gl('pc10_outputs')[0]; P3 = gl('pc03_outputs')[0]
D0 = pd.read_csv(P10+'/fives_c_per_image.csv', index_col=0); D0.index = D0.index.astype(str)
print('PC10 per-image rows', len(D0), '| categories', D0.category.value_counts().to_dict())
# (1) PC10 Bland-Altman for vessel density, same code as PC10 cell 3
def ols(X, y):
    ok = ~np.isnan(X).any(1) & ~np.isnan(y); return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
e_all, mn_all = D0['err_vessel_density'].values.astype(float), D0['mean_vessel_density'].values.astype(float)
ok = ~np.isnan(e_all) & ~np.isnan(mn_all); e, mn = e_all[ok], mn_all[ok]; n = len(e)
bias, sd = e.mean(), e.std(ddof=1); sl = ols(np.c_[np.ones(n), mn], e)[1]; ic = ols(np.c_[np.ones(n), mn], e)[0]
BA = dict(n=n, bias=bias, loa_lo=bias-1.96*sd, loa_hi=bias+1.96*sd, prop_slope=sl, prop_intercept=ic)
print('Bland-Altman VD:', {k: round(float(v), 5) for k, v in BA.items()})
assert n == 796 and abs(bias - (-0.01965)) < 6e-6 and abs(BA['loa_lo'] - (-0.03320)) < 6e-6 and abs(BA['loa_hi'] - (-0.00610)) < 6e-6 and abs(sl - 0.13837) < 6e-6, 'PC10 Bland-Altman not reproduced'
# (2) PC10 VD error per SD of RPS adjusted for category, same code and bootstrap (2,000, seed 11) as PC10 cell 3
N0 = len(D0); rng = np.random.default_rng(11); REPS0 = [rng.integers(0, N0, N0) for _ in range(2000)]
cats0 = pd.get_dummies(D0.category, drop_first=True).astype(float).values
x = D0['rps'].values.astype(float); sx = np.nanstd(x); X = np.c_[np.ones(N0), x/sx, cats0]
b_rps = ols(X, e_all)[1]; bs = np.array([ols(X[j], e_all[j])[1] for j in REPS0]); rps_lo, rps_hi = np.nanpercentile(bs, [2.5, 97.5])
print('VD error per SD of RPS, adjusted for category:', round(b_rps, 5), [round(rps_lo, 5), round(rps_hi, 5)], '| SD of RPS in FIVES', round(sx, 5))
assert abs(b_rps - (-0.00133)) < 6e-6 and abs(rps_lo - (-0.00195)) < 6e-6 and abs(rps_hi - (-0.00075)) < 6e-6, 'PC10 RPS slope not reproduced'
# (3) PC11 reject analysis, M1 grades matched on file stems (verbatim from PC11 cell 4)
D = D0.copy()
QQ = pd.concat([pd.read_csv(p) for p in glob.glob(P3+'/chunk*/*.csv') if os.path.basename(p) != 'crop_info.csv' and 'Prediction' in pd.read_csv(p, nrows=1).columns], ignore_index=True)
QQ['uid'] = QQ.Name.astype(str).map(lambda n: os.path.basename(n).rsplit('.', 1)[0])
D['m1'] = QQ.drop_duplicates('uid').set_index('uid').Prediction.reindex(D.index)
D = D[D.m1.notna() & D.rps.notna() & D['L'].notna() & D.proj_E.notna()].copy(); D['reject'] = (D.m1 == 2).astype(float)
print('images', len(D), '| rejects', int(D.reject.sum()), '| by category', D.groupby('category').reject.agg(['sum', 'size']).astype(int).to_dict('index'))
CATS = [c for c in sorted(D.category.unique()) if c != 'N']; Cm = np.column_stack([(D.category == c).astype(float).values for c in CATS])
def logit(Xm, y, it=100):
    b = np.zeros(Xm.shape[1])
    for _ in range(it):
        p = 1/(1 + np.exp(-np.clip(Xm @ b, -30, 30))); W = p*(1 - p)
        try: st = np.linalg.solve(Xm.T @ (Xm*W[:, None]) + 1e-10*np.eye(Xm.shape[1]), Xm.T @ (y - p))
        except np.linalg.LinAlgError: return np.full(Xm.shape[1], np.nan)
        b = b + st
        if np.max(np.abs(st)) < 1e-9: break
    return b if np.all(np.isfinite(b)) and np.max(np.abs(b)) < 25 else np.full(Xm.shape[1], np.nan)
N = len(D); y = D.reject.values; rg = np.random.default_rng(11); REPS = [rg.integers(0, N, N) for _ in range(2000)]
t = pd.qcut(D.rps, 3, labels=False).values; T1, T2 = (t == 1).astype(float), (t == 2).astype(float)
XT = np.c_[np.ones(N), T1, T2, Cm]
def stdp(Xm, yy, idx):
    b = logit(Xm[idx], yy[idx])
    if np.isnan(b).any(): return [np.nan]*3
    out = []
    for k in range(3):
        Xk = Xm[idx].copy(); Xk[:, 1] = float(k == 1); Xk[:, 2] = float(k == 2); out.append(float(np.mean(1/(1 + np.exp(-(Xk @ b))))))
    return out
s0 = stdp(XT, y, np.arange(N)); sb = np.array([stdp(XT, y, j) for j in REPS]); ci = np.nanpercentile(sb, [2.5, 97.5], axis=0)
print('category-standardised reject probability by RPS tertile:', [round(v, 3) for v in s0], '| 95% CI', ci.round(3).T.tolist())
assert [round(v, 3) for v in s0] == [0.108, 0.1, 0.385] and int(D.reject.sum()) == 163 and N == 800, 'PC11 reject results not reproduced'
D['tert'] = np.array(['low', 'mid', 'high'])[t]
ct = D.groupby(['category', 'tert']).reject.agg(['sum', 'size']).astype(int)
PC11 = {'N': [(0, 36), (1, 76), (15, 88)], 'D': [(17, 90), (15, 78), (16, 32)], 'G': [(2, 11), (5, 51), (80, 138)], 'A': [(7, 130), (5, 61), (0, 9)]}
for c, v in PC11.items():
    got = [tuple(ct.loc[(c, k)]) for k in ('low', 'mid', 'high')]; print(c, got); assert got == v, ('PC11 counts not reproduced', c, got, v)
print('all built-in checks passed | cell 1 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

C2 = r'''# Cell 2 - Figure 5 (style matches tools/make_figures_3_4.py)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OI = dict(blue='#0072B2', orange='#E69F00', green='#009E73', verm='#D55E00', purple='#CC79A7', sky='#56B4E9', grey='#7F7F7F')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                     'legend.fontsize': 6.8, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'savefig.dpi': 300, 'pdf.fonttype': 42})
CN = {'A': 'AMD', 'D': 'DR', 'N': 'Normal', 'G': 'Glaucoma'}; ORD = ['A', 'D', 'N', 'G']; CC = {'A': OI['green'], 'D': OI['orange'], 'N': OI['blue'], 'G': OI['verm']}
fig = plt.figure(figsize=(6.85, 3.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.38)
# (a) Bland-Altman, vessel density
ax = fig.add_subplot(gs[0]); P = D0[['mean_vessel_density', 'err_vessel_density', 'rps']].dropna().join(D[['m1']], how='left')
rej = P.m1 == 2; vmin, vmax = np.nanpercentile(D0.rps, [2, 98])
sc = ax.scatter(P.mean_vessel_density[~rej], P.err_vessel_density[~rej], c=P.rps[~rej], cmap='cividis', vmin=vmin, vmax=vmax, s=5, lw=0, alpha=0.85)
ax.scatter(P.mean_vessel_density[rej], P.err_vessel_density[rej], facecolors='none', edgecolors=plt.cm.cividis((P.rps[rej]-vmin)/(vmax-vmin)), s=9, lw=0.6)
for v, ls in ((BA['bias'], '-'), (BA['loa_lo'], '--'), (BA['loa_hi'], '--')): ax.axhline(v, color='k', lw=0.8, ls=ls)
ax.axhline(0, color=OI['grey'], lw=0.5, ls=':')
xx = np.linspace(np.nanmin(P.mean_vessel_density), np.nanmax(P.mean_vessel_density), 50); ax.plot(xx, BA['prop_intercept'] + BA['prop_slope']*xx, color=OI['verm'], lw=1.0)
ax.set_xlabel('Mean of AutoMorph and manual'); ax.set_ylabel('AutoMorph minus manual')
ax.set_title('Vessel density, agreement', pad=4)
cax = ax.inset_axes([0.55, 0.9, 0.4, 0.035]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.set_label('RPS', fontsize=5.8, labelpad=1); cb.ax.tick_params(labelsize=5.4, length=1.5, pad=1); cb.ax.xaxis.set_label_position('top')
ax.legend(handles=[Line2D([], [], color='k', lw=0.8, label=f"bias {BA['bias']:.4f}"), Line2D([], [], color='k', ls='--', lw=0.8, label='95% limits of agreement'),
                   Line2D([], [], color=OI['verm'], lw=1.0, label='proportional bias'), Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=3.5, label='graded reject')],
          loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False, fontsize=5.8, handlelength=1.6, columnspacing=1.0)
# (b) VD error against RPS by category
ax = fig.add_subplot(gs[1]); z = (D0.rps - np.nanmean(D0.rps.values.astype(float)))/np.nanstd(D0.rps.values.astype(float))
for c in ORD:
    m = (D0.category == c) & z.notna() & D0.err_vessel_density.notna()
    ax.scatter(z[m], D0.err_vessel_density[m], s=4, lw=0, alpha=0.55, color=CC[c])
    bb = np.polyfit(z[m], D0.err_vessel_density[m], 1); xs = np.linspace(z[m].min(), z[m].max(), 20); ax.plot(xs, np.polyval(bb, xs), color=CC[c], lw=1.3, label=CN[c])
    print('(b) category', c, 'n', int(m.sum()), 'within-category slope per SD', round(bb[0], 5))
ax.axhline(0, color=OI['grey'], lw=0.5, ls=':')
ax.set_xlabel('RPS, standardised within FIVES (SD)'); ax.set_ylabel('Vessel-density error'); ax.set_title('Error against pigmentation', pad=4)
ax.text(0.5, -0.2, f'Slope adjusted for category: {b_rps:.5f} per SD\n(95% CI {rps_lo:.5f} to {rps_hi:.5f})', transform=ax.transAxes, fontsize=5.8, va='top', ha='center')
ax.legend(loc='upper right', frameon=False, fontsize=5.6, handlelength=1.2, ncol=2, columnspacing=0.8)
# (c) share graded reject by RPS tertile within category, and category-standardised
ax = fig.add_subplot(gs[2]); TC = ['#C6DBEF', '#6BAED6', '#08519C']; w = 0.26
def wilson(k, n, zz=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k/n; d = 1 + zz**2/n; c = (p + zz**2/(2*n))/d; h = zz*np.sqrt(p*(1-p)/n + zz**2/(4*n*n))/d; return (c - h, c + h)
for i, c in enumerate(ORD):
    for j, k in enumerate(('low', 'mid', 'high')):
        kk, nn = ct.loc[(c, k)]; p = kk/nn; lo, hi = wilson(kk, nn); xpos = 1.18*i + (j-1)*w
        ax.bar(xpos, p, width=w*0.92, color=TC[j], edgecolor='none'); ax.errorbar(xpos, p, yerr=[[p-lo], [hi-p]], color='k', lw=0.6, capsize=1.2)
        ax.text(xpos, hi + 0.02, f'{kk}/{nn}', rotation=90, ha='center', va='bottom', fontsize=5.2)
        print('(c)', c, k, kk, nn, round(p, 3), 'Wilson', round(lo, 3), round(hi, 3))
i = 1.18*len(ORD) + 0.25
for j in range(3):
    xpos = i + (j-1)*w; ax.bar(xpos, s0[j], width=w*0.92, color=TC[j], edgecolor='k', lw=0.5, hatch='///')
    ax.errorbar(xpos, s0[j], yerr=[[s0[j]-ci[0][j]], [ci[1][j]-s0[j]]], color='k', lw=0.6, capsize=1.2)
ax.set_xticks([1.18*k for k in range(len(ORD))] + [i]); ax.set_xticklabels([CN[c] for c in ORD] + ['All\n(standardised)'], fontsize=6)
ax.set_ylim(0, 1.05); ax.set_xlim(-0.5, i + 0.6); ax.set_ylabel('Share graded reject by AutoMorph'); ax.set_title('Quality gating by pigmentation', pad=4)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=TC[j], label=k) for j, k in enumerate(('lowest', 'middle', 'highest'))], title='RPS third', title_fontsize=5.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=5.8, handlelength=1.2, columnspacing=0.8)
for a, lab in zip(fig.axes[:3], 'abc'):
    a.text(-0.02, 1.08, lab, transform=a.transAxes, fontweight='bold', fontsize=8.5, va='bottom')
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.1, right=0.975, top=0.9, bottom=0.3)
fig.savefig(OUT/'fig5_experiment_C.png'); fig.savefig(OUT/'fig5_experiment_C.pdf'); plt.close(fig)
print('standardised shares', [round(v, 3) for v in s0], 'CI', ci.round(3).T.tolist())
print('saved', sorted(p.name for p in OUT.iterdir()), '| TOTAL minutes', round((time.time()-T_START)/60, 1))'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC14 - Paper C Figure 5 (experiment C, FIVES), CPU
Inputs: pc10-c-fives-m3-cpu outputs (FIVES per-image), pc03-fives-gpu outputs (AutoMorph M1 grades). FIVES is CC BY 4.0; no BRSET data.
Cell 1 reproduces logged PC10 and PC11 numbers (asserts) before anything is drawn.""")
code(C1); code(C2)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc14_fig5_fives_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
