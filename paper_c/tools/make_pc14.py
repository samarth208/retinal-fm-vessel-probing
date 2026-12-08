"""Builds notebooks/pc14_fig5_fives_cpu.ipynb, version 3 (Figures 5 and 2, FIVES, CPU; second figure review, style unchanged). Plan logged before running (experiment log, 2026-12-07).
Uses only FIVES-derived outputs (CC BY 4.0) and the FIVES images. No BRSET data.
Cell 1 (unchanged from v1): load; M1 grades matched on file stems as PC11 cell 4; asserts that reproduce logged PC10 and PC11 numbers.
Cell 2: Figure 5, v2. (a) Bland-Altman for vessel density, points coloured by RPS (cividis), reject-graded images as open circles with
  RPS-coloured edges, mean bias, 95% limits of agreement, proportional-bias line, colour bar outside the panel. (b) vessel-density error
  against standardised RPS, with the PRIMARY model drawn: one common RPS slope and category intercepts (PC10 model). (c) share graded
  reject by RPS third within category (Wilson 95% CI, counts) and the category-standardised shares (PC11 bootstrap CI).
Cell 3: Figure 2, v2. Same image rule as PC11 cell 5 (asserted tr_552_N); panels original, E10, EG, EH (no noise) and the error overlay in
  Okabe-Ito colours (white both, orange manual only, sky blue AutoMorph only) with a legend; second row = zoom of one square (side 1/4
  of the image) chosen by a fixed rule: inside the field of view, most manual-only pixels.
v3 changes: Figure 5 panel titles with valid n, panel b renamed, panel c in percent with tertiles named as cut over all 800 FIVES images,
  equal-weight direct standardisation printed as a sensitivity check (image bootstrap, same replicates); Figure 2 panel e renamed.
Style: 17.0 cm wide, text >= 8 pt, bold lowercase panel letters, 600 dpi PNG (+ PDF for Figure 5). Plotted values are printed."""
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

C2 = r'''# Cell 2 - Figure 5, version 3 (agreed style: Okabe-Ito categories, cividis for RPS, 17.0 cm, text >= 8 pt, 600 dpi PNG + PDF)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
OI = dict(blue='#0072B2', orange='#E69F00', green='#009E73', verm='#D55E00', purple='#CC79A7', sky='#56B4E9', grey='#7F7F7F')
FS = 8; W = 17.0/2.54; CI_LW = 1.2
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS, 'xtick.labelsize': FS, 'ytick.labelsize': FS,
                     'legend.fontsize': FS, 'axes.linewidth': 0.6, 'savefig.dpi': 600, 'pdf.fonttype': 42, 'mathtext.default': 'regular', 'figure.facecolor': 'white'})
def title(ax, letter, text): ax.set_title(r'$\mathbf{' + letter + '}$  ' + text, loc='left', pad=4)
CN = {'A': 'AMD', 'D': 'DR', 'N': 'Normal', 'G': 'Glaucoma'}; ORD = ['A', 'D', 'N', 'G']; CC = {'A': OI['green'], 'D': OI['orange'], 'N': OI['blue'], 'G': OI['verm']}
CMAP = plt.cm.cividis
fig = plt.figure(figsize=(W, 6.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.62, wspace=0.55)
# (a) Bland-Altman, vessel density
ax = fig.add_subplot(gs[0, 0]); P = D0[['mean_vessel_density', 'err_vessel_density', 'rps']].dropna().join(D[['m1']], how='left')
rej = (P.m1 == 2).values; vmin, vmax = np.nanpercentile(D0.rps, [2, 98]); nrm = plt.Normalize(vmin, vmax)
sc = ax.scatter(P.mean_vessel_density[~rej], P.err_vessel_density[~rej], c=P.rps[~rej], cmap=CMAP, norm=nrm, s=6, lw=0, alpha=0.9)
ax.scatter(P.mean_vessel_density[rej], P.err_vessel_density[rej], facecolors='none', edgecolors=CMAP(nrm(P.rps[rej].values)), s=12, lw=0.7)
ax.axhline(BA['bias'], color='k', lw=1.0); [ax.axhline(v, color='k', lw=0.9, ls='--') for v in (BA['loa_lo'], BA['loa_hi'])]
ax.axhline(0, color=OI['grey'], lw=0.6, ls=':')
xx = np.linspace(np.nanmin(P.mean_vessel_density), np.nanmax(P.mean_vessel_density), 50); ax.plot(xx, BA['prop_intercept'] + BA['prop_slope']*xx, color=OI['verm'], lw=1.3)
ax.set_xlabel('Mean of AutoMorph and manual'); ax.set_ylabel('AutoMorph minus manual'); title(ax, 'a', f'Vessel density (n = {len(P)})')
cb = fig.colorbar(sc, ax=ax, fraction=0.06, pad=0.03); cb.set_label('RPS')
print('(a) n plotted', len(P), '| graded reject among plotted', int(rej.sum()), '| bias', round(BA['bias'], 6), '| LoA', round(BA['loa_lo'], 6), round(BA['loa_hi'], 6),
      '| proportional line: intercept', round(BA['prop_intercept'], 6), 'slope', round(BA['prop_slope'], 6), '| RPS colour range', round(vmin, 2), round(vmax, 2))
ax.legend(handles=[Line2D([], [], color='k', lw=1.0, label=f"mean bias ({BA['bias']:.4f})"), Line2D([], [], color='k', ls='--', lw=0.9, label='95% limits of agreement'),
                   Line2D([], [], color=OI['verm'], lw=1.3, label='proportional bias'), Line2D([], [], marker='o', ls='', mfc='none', mec='k', ms=4, label='graded reject')],
          loc='upper center', bbox_to_anchor=(0.55, -0.22), ncol=2, frameon=False, handlelength=1.6, columnspacing=1.0)
# (b) VD error against RPS: primary model = common RPS slope, category intercepts (PC10 cell 3 model, x/sx unscaled)
ax = fig.add_subplot(gs[0, 1]); sx0 = np.nanstd(D0.rps.values.astype(float)); mu0 = np.nanmean(D0.rps.values.astype(float))
beta = ols(X, e_all); cat_names = sorted(D0.category.unique())[1:]   # get_dummies(drop_first=True) column order
assert abs(beta[1] - b_rps) < 1e-12
for c in ORD:
    m = (D0.category == c).values & ~np.isnan(e_all) & ~np.isnan(x)
    z = (x[m] - mu0)/sx0
    ax.scatter(z, e_all[m], s=5, lw=0, alpha=0.5, color=CC[c])
    off = beta[2 + cat_names.index(c)] if c in cat_names else 0.0
    zs = np.linspace(z.min(), z.max(), 20); ax.plot(zs, beta[0] + off + beta[1]*(zs + mu0/sx0), color=CC[c], lw=1.6, label=CN[c])
    print('(b) category', c, 'n', int(m.sum()), '| fitted intercept at mean RPS', round(beta[0] + off + beta[1]*mu0/sx0, 6), '| common slope', round(beta[1], 6))
ax.axhline(0, color=OI['grey'], lw=0.6, ls=':')
ax.set_xlabel('RPS, standardised within FIVES (SD)'); ax.set_ylabel('Vessel-density error'); title(ax, 'b', 'Error versus retinal pigmentation score')
nb = int((~np.isnan(e_all) & ~np.isnan(x)).sum()); print('(b) n in model', nb)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.2)
ax.text(0.03, 0.03, f'n = {nb}; common slope {b_rps:.5f} per SD\n(95% CI {rps_lo:.5f} to {rps_hi:.5f})', transform=ax.transAxes, va='bottom', ha='left', bbox=dict(fc='white', ec='none', alpha=0.85, pad=1.5))
# (c) share graded reject by RPS third within category (Wilson 95% CI) and category-standardised shares (bootstrap 95% CI)
ax = fig.add_subplot(gs[1, :]); TC = [CMAP(0.12), CMAP(0.5), CMAP(0.88)]; w = 0.26
def wilson(k, n, zz=1.96):
    p = k/n; d = 1 + zz**2/n; c = (p + zz**2/(2*n))/d; h = zz*np.sqrt(p*(1-p)/n + zz**2/(4*n*n))/d; return (max(c - h, 0.0), min(c + h, 1.0))
for i, c in enumerate(ORD):
    for j, k in enumerate(('low', 'mid', 'high')):
        kk, nn = ct.loc[(c, k)]; p = kk/nn; lo, hi = wilson(kk, nn); xpos = i + (j-1)*w
        ax.bar(xpos, 100*p, width=w*0.92, color=TC[j], edgecolor='none'); ax.errorbar(xpos, 100*p, yerr=[[100*(p-lo)], [100*(hi-p)]], color='k', lw=CI_LW, capsize=2)
        ax.text(xpos, 100*hi + 2, f'{kk}/{nn}', rotation=90, ha='center', va='bottom')
        print('(c)', c, k, kk, nn, round(p, 4), 'Wilson', round(lo, 4), round(hi, 4))
i0 = len(ORD) + 0.3
for j in range(3):
    xpos = i0 + (j-1)*w; ax.bar(xpos, 100*s0[j], width=w*0.92, color=TC[j], edgecolor='k', lw=0.6, hatch='///')
    ax.errorbar(xpos, 100*s0[j], yerr=[[100*(s0[j]-ci[0][j])], [100*(ci[1][j]-s0[j])]], color='k', lw=CI_LW, capsize=2)
    print('(c) standardised', ('low', 'mid', 'high')[j], round(s0[j], 4), 'bootstrap CI', round(ci[0][j], 4), round(ci[1][j], 4))
ax.set_xticks(list(range(len(ORD))) + [i0]); ax.set_xticklabels([CN[c] for c in ORD] + ['All, category-\nstandardised'])
ax.set_ylim(0, 100); ax.set_xlim(-0.55, i0 + 0.55); ax.set_ylabel('Graded reject (%)'); title(ax, 'c', f'Quality grading by RPS tertile (tertiles cut across all {N} FIVES images), by disease category')
ax.legend(handles=[Patch(color=TC[j], label=k) for j, k in enumerate(('lowest RPS tertile', 'middle RPS tertile', 'highest RPS tertile'))], loc='upper left', frameon=False, ncol=3)
for a in fig.axes:
    for sp in ('top', 'right'): a.spines[sp].set_visible(False)
fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.09)
fig.savefig(OUT/'fig5_experiment_C.png'); fig.savefig(OUT/'fig5_experiment_C.pdf'); plt.close(fig)
# sensitivity check (v3): equal-weight direct standardisation of the observed category x tertile shares, same image-bootstrap replicates
cat_ = D.category.values
def direct(idx):
    out = []
    for k in range(3):
        ps = []
        for c in ORD:
            m = (cat_[idx] == c) & (t[idx] == k)
            ps.append(y[idx][m].mean() if m.sum() > 0 else np.nan)
        out.append(float(np.mean(ps)))
    return out
d0 = direct(np.arange(N)); db = np.array([direct(j) for j in REPS]); dci = np.nanpercentile(db, [2.5, 97.5], axis=0)
print('(c) sensitivity: equal-weight direct standardisation by RPS tertile', [round(v, 4) for v in d0], '| 95% CI', dci.round(4).T.tolist(),
      '| replicates with an empty cell', int(np.isnan(db).any(1).sum()), '| high/low ratio', round(d0[2]/d0[0], 2), '| model-based high/low ratio', round(s0[2]/s0[0], 2),
      '| unadjusted high/low ratio', round(float(y[t == 2].mean()/y[t == 0].mean()), 2))
assert [round(v, 3) for v in d0] == [0.106, 0.096, 0.313], d0
print('cell 2 saved | minutes', round((time.time()-T_START)/60, 1), flush=True)'''

C3 = r'''# Cell 3 - Figure 2, version 3: the FIVES example image (CC BY 4.0), same image rule as PC11 cell 5, redrawn to the agreed style
import subprocess, sys, types
from PIL import Image
WORK = pathlib.Path('/kaggle/working/tmp'); WORK.mkdir(parents=True, exist_ok=True)
Y_W = np.array([0.2126, 0.7152, 0.0722])   # colour helpers copied verbatim from paper_c/tools/recolor.py (as in PC11 cell 2)
def srgb_to_linear(u8):
    x = np.asarray(u8, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def linear_to_srgb_u8(lin):
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)
def luminance(lin): return lin @ Y_W
def render(lin, t): return linear_to_srgb_u8(lin * np.asarray(t)[None, None, :])
def get_fp():
    AM = WORK/'AutoMorph_m0'
    if not AM.exists():
        subprocess.run(['git','clone','--filter=blob:none','--sparse','https://github.com/rmaphoh/AutoMorph.git',str(AM)], capture_output=True, text=True)
        subprocess.run(['git','-C',str(AM),'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)
        subprocess.run(['git','-C',str(AM),'sparse-checkout','set','--no-cone','/M0_Preprocess/fundus_prep.py'], capture_output=True, text=True)
    sys.path.insert(0, str(AM/'M0_Preprocess')); import fundus_prep as FPm; return FPm
FP = get_fp()
PC1 = gl('pc01_outputs')[0]; CAL0 = json.load(open(PC1+'/calibration.json'))
F = pd.read_csv(P3+'/fives_files.csv'); F['uid'] = F.uid.astype(str)
if not os.path.exists(F.path.iloc[0]):
    root = gl('fundus-image-dataset-for-vessel-segmentation')[0]; fix = lambda p: os.path.join(root, *pathlib.Path(p).parts[-3:])
    F['path'] = F.path.map(fix); F['gt_path'] = F.gt_path.map(fix)
Nn = D[(D.category == 'N') & (D.m1 != 2) & D.dice.notna()]; uid = (Nn.rps - Nn.rps.median()).abs().idxmin(); r = F.set_index('uid').loc[uid]
print('example image', uid, r.file, '| RPS', round(float(D.at[uid, 'rps']), 2), '| L*', round(float(D.at[uid, 'L']), 1), '| Dice', round(float(D.at[uid, 'dice']), 3),
      '| sensitivity', round(float(D.at[uid, 'sens']), 3), '| M1 grade', int(D.at[uid, 'm1']))
assert uid == 'tr_552_N', uid
img = FP.imread(r.path); gt = (np.array(Image.open(r.gt_path).convert('L')) > 127).astype(np.uint8)*255
crop, _, _, lab_, *_ = FP.process_without_gb(img.copy(), gt, [], [], [])
crop = np.ascontiguousarray(crop[..., :3]).astype(np.uint8); man = lab_ > 127
cdir = [c for c in glob.glob(P3+'/chunk*') if os.path.exists(f'{c}/M2/binary_vessel/raw_binary/{uid}.png')][0]
am = np.array(Image.open(f'{cdir}/M2/binary_vessel/raw_binary/{uid}.png').convert('L')) > 0
if man.shape != am.shape: man = np.array(Image.fromarray(man.astype(np.uint8)*255).resize(am.shape[::-1], Image.NEAREST)) > 0
if crop.shape[:2] != am.shape: crop = np.array(Image.fromarray(crop).resize(am.shape[::-1], Image.BICUBIC))
lin = srgb_to_linear(crop); fov = crop.mean(2) > 15
TE = np.exp(np.array(CAL0['E_logT'], float)); gE = float(luminance(lin*TE)[fov].mean()/luminance(lin)[fov].mean())
def rend(T):
    o = render(lin, T); o[~fov] = crop[~fov]; return o
OKO, OKS = np.array([230, 159, 0]), np.array([86, 180, 233])   # Okabe-Ito orange (missed) and sky blue (AutoMorph only)
ov = np.zeros(am.shape + (3,), np.uint8); ov[am & man] = 255; ov[man & ~am] = OKO; ov[am & ~man] = OKS
PAN = [('Original', crop), ('E10 colour', rend(TE)), ('EG darkening', rend(np.full(3, gE))), ('EH hue', rend(TE/gE)), ('Segmentation\nagreement', ov)]
# zoom region, rule fixed here: square of side 1/4 of the image, inside the field of view, with the most missed (manual-only) vessel pixels
Hh, Ww = am.shape; S = Hh//4; miss = (man & ~am).astype(np.int64); cs = miss.cumsum(0).cumsum(1); cs = np.pad(cs, ((1, 0), (1, 0)))
best, by, bx = -1, 0, 0
for y0 in range(0, Hh - S, 8):
    for x0 in range(0, Ww - S, 8):
        if fov[y0 + S//2, x0 + S//2] and fov[y0, x0] and fov[y0 + S - 1, x0 + S - 1] and fov[y0, x0 + S - 1] and fov[y0 + S - 1, x0]:
            v = cs[y0+S, x0+S] - cs[y0, x0+S] - cs[y0+S, x0] + cs[y0, x0]
            if v > best: best, by, bx = v, y0, x0
print('zoom box (y, x, side)', by, bx, S, '| missed pixels in box', int(best), 'of', int(miss.sum()), '| E10 luminance factor', round(gE, 3),
      '| pixels: both', int((am & man).sum()), 'missed', int((man & ~am).sum()), 'AutoMorph only', int((am & ~man).sum()))
import matplotlib.patches as mpatches
fig, axs = plt.subplots(2, 5, figsize=(W, 3.35), gridspec_kw=dict(height_ratios=[1, 1]))
for k, (tt, im) in enumerate(PAN):
    a = axs[0, k]; a.imshow(im, interpolation='lanczos'); a.axis('off'); title(a, 'abcde'[k], tt)
    a.add_patch(mpatches.Rectangle((bx, by), S, S, fill=False, ec='#BBBBBB', lw=0.9, ls='--'))
    b = axs[1, k]; b.imshow(im[by:by+S, bx:bx+S], interpolation='nearest'); b.set_xticks([]); b.set_yticks([])
    for sp in b.spines.values(): sp.set_edgecolor('#999999'); sp.set_linewidth(0.6)
axs[1, 0].set_ylabel('zoom', fontsize=FS)
fig.legend(handles=[Patch(fc='white', ec='k', lw=0.6, label='vessel in both'), Patch(color=OI['orange'], label='manual only (missed by AutoMorph)'),
                    Patch(color=OI['sky'], label='AutoMorph only')], loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(left=0.04, right=0.995, top=0.885, bottom=0.12, wspace=0.05, hspace=0.06)
fig.savefig(OUT/'fig2_example_fives.png'); plt.close(fig)
print('saved', sorted(p.name for p in OUT.iterdir()), '| TOTAL minutes', round((time.time()-T_START)/60, 1))'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC14 v3 - Paper C Figures 5 and 2 (FIVES), CPU (second figure review; style unchanged)
Inputs: pc10-c-fives-m3-cpu outputs (FIVES per-image), pc03-fives-gpu outputs (AutoMorph M1 grades). FIVES is CC BY 4.0; no BRSET data.
Cell 1 reproduces logged PC10 and PC11 numbers (asserts) before anything is drawn.""")
code(C1); code(C2); code(C3)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc14_fig5_fives_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
