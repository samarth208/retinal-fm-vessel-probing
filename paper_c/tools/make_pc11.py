"""Builds notebooks/pc11_checks_cpu.ipynb (reviewer checks, CPU). Plan logged before running (experiment log, 2026-12-07).
Cell 1: PC07 cell 1 verbatim (analysis set, margins, labels), OUT = pc11_outputs. Cell 2: four colour helpers copied verbatim from tools/recolor.py.
Cell 3 (width scale, item 2): AutoMorph widths = (vessel area / skeleton length on the 912 grid) x Scale_resolution, with
  Scale_resolution = 0.008 mm x 1000 x (2 x crop radius / 912) (EyeQ_process_main.py and retipy global_cal at 9a953e5).
  (a) radius, Scale_resolution and original image size by camera for the 2,425 originals;
  (b) camera (Nikon) and age coefficients for the three widths in AutoMorph units and in 912-grid units (width / Scale_resolution),
      same covariates, complete cases and patient-clustered bootstrap (2,000, seed 11) as PC08, uncorrected only;
  (c) experiment B: crop radius and Scale_resolution of every recoloured copy vs its P0 copy, and P0 vs the original.
Cell 4 (item 1): FIVES AutoMorph reject grade (M1 = 2) on RPS, L* and proj_E (per SD within FIVES), logistic regression unadjusted and
  adjusted for disease category; image bootstrap 2,000, seed 11; category-standardised reject probability by RPS tertile; reject share by
  category x RPS tertile (descriptive).
Cell 5 (item 7): example figure on one FIVES image (CC BY 4.0): original, E10, EG, EH (no noise, illustration only) and AutoMorph map
  vs manual mask. Image rule fixed now: normal category, not graded reject, RPS closest to the normal-category median.
Only aggregates are printed; BRSET per-image values stay on Kaggle (DUA)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc07 = json.load(open(ROOT/'notebooks'/'pc07_g_colour_cpu.ipynb'))
s07 = [''.join(c['source']) for c in pc07['cells'] if c['cell_type'] == 'code']
c1 = s07[0].replace("OUT = WORK/'pc07_outputs'", "OUT = WORK/'pc11_outputs'"); assert c1 != s07[0]
c2 = r"""# Cell 2 - colour helpers copied verbatim from paper_c/tools/recolor.py (srgb_to_linear, linear_to_srgb_u8, luminance, render); used by the figure only
import types
Y_W = np.array([0.2126, 0.7152, 0.0722])        # linear-RGB luminance weights (Rec. 709 / sRGB)
def srgb_to_linear(u8):
    x = np.asarray(u8, dtype=np.float64) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
def linear_to_srgb_u8(lin):
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)
def luminance(lin):
    return lin @ Y_W
def render(lin, t, extra_noise=None):
    out = lin * np.asarray(t)[None, None, :]
    if extra_noise is not None:
        out = out + extra_noise
    return linear_to_srgb_u8(out)
R = types.SimpleNamespace(srgb_to_linear=srgb_to_linear, linear_to_srgb_u8=linear_to_srgb_u8, luminance=luminance, render=render)
print('colour helpers loaded')"""

CELL3 = r'''# Cell 3 - width scale (AutoMorph Scale_resolution) by camera, camera coefficient in two units, and crop stability in experiment B
INP = '/kaggle/input'; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def gl(pat):
    r = sorted(glob.glob(f'{INP}/**/{pat}', recursive=True)); print(pat, len(r), r[:3]); return r
def rc(paths):
    t = [pd.read_csv(p) for p in paths]
    t = pd.concat(t, ignore_index=True) if t else pd.DataFrame(columns=['Name', 'radius', 'Scale_resolution'])
    t['image_id'] = t.Name.map(base_id); t['cond'] = t.Name.map(variant); return t
# (a) originals
P2 = gl('pb02_outputs'); CO = rc([p for P in P2 for p in glob.glob(P+'/chunk*/M0/crop_info.csv')])
co = CO[CO.cond == 'orig'].drop_duplicates('image_id').set_index('image_id').reindex(ana.image_id)
print('crop_info rows for originals', int(co.radius.notna().sum()), 'of', len(ana))
co['camera'] = ana.camera.values
def isz(iid):
    try:
        with Image.open(os.path.join(IMAGES_DIR, iid + '.jpg')) as im: return im.size
    except Exception: return (np.nan, np.nan)
sz = np.array([isz(i) for i in ana.image_id], float); co['img_w'], co['img_h'] = sz[:, 0], sz[:, 1]
q = lambda s: f'{s.median():.3f} [{s.quantile(.25):.3f}, {s.quantile(.75):.3f}] (min {s.min():.3f}, max {s.max():.3f})'
for cam, g in co.groupby('camera'):
    print(f'{cam}: n {len(g)} | radius px {q(g.radius)} | Scale_resolution {q(g.Scale_resolution)} | image w x h (most common)',
          (g.img_w.astype(str) + ' x ' + g.img_h.astype(str)).value_counts().head(3).to_dict())
print('implied resolution assumption: Scale_resolution = 8 um x 2 x radius / 912; check max |SR - 8*2*r/912|:',
      round(float((co.Scale_resolution - 8*2*co.radius/912).abs().max()), 6))
# (b) camera coefficient in AutoMorph units and in 912-grid units
lab = labels.set_index('image_id'); ids = ana.image_id
def col(name): return ids.map(lab[name]) if name in lab.columns else pd.Series(np.nan, index=ids.index)
X = pd.DataFrame(index=ids)
X['age10'] = pd.to_numeric(col('patient_age'), errors='coerce').values/10
sx = pd.to_numeric(col('patient_sex'), errors='coerce'); X['female'] = np.where(sx.isna(), np.nan, (sx == 2).astype(float))
dbr = col('diabetes').astype(str).str.strip().str.lower()
X['diabetes'] = dbr.map(lambda s: 1.0 if s in ('yes','1','1.0','true','sim') else (0.0 if s in ('no','0','0.0','false','nao','não') else np.nan)).values
if 'diabetic_retinopathy' in lab.columns: dr = pd.to_numeric(col('diabetic_retinopathy'), errors='coerce')
else: dr = (pd.to_numeric(col('DR_ICDR'), errors='coerce') > 0).where(pd.to_numeric(col('DR_ICDR'), errors='coerce').notna())
X['any_dr'] = dr.astype(float).values
cm = col('comorbidities'); cms = cm.astype(str).str.strip()
X['hypertension'] = np.where(cm.isna() | cms.isin(['', 'nan', 'None']), np.nan, cms.str.lower().str.contains('hypertension').astype(float))
X['nikon'] = ana.camera.astype(str).str.upper().str.contains('NIKON').astype(float).values
COV = ['age10','female','diabetes','any_dr','hypertension','nikon']
print('complete-case originals', int(X[COV].notna().all(1).sum()), '(PC08: 1212)')
def bnd(v, k):
    lo, hi = MARG[k]['bounds']; v = pd.to_numeric(v, errors='coerce').replace(-1, np.nan); return v.where((v >= lo) & (v <= hi))
pid_o = ana.patient_id.values; up = np.unique(pid_o); rng = np.random.default_rng(11)
W_REPS = [pd.Series(rng.choice(up, len(up))).value_counts() for _ in range(2000)]
def wls(Xm, y, w):
    ok = ~np.isnan(Xm).any(1) & ~np.isnan(y) & (w > 0); sw = np.sqrt(w[ok])
    return np.linalg.lstsq(Xm[ok]*sw[:, None], y[ok]*sw, rcond=None)[0]
XA = np.c_[np.ones(len(X)), X[COV].values.astype(float)]; ones = pd.Series(1, index=up)
SR = co.Scale_resolution.values.astype(float); RES = []
for k in ['mean_width', 'arteriolar_width', 'venular_width']:
    y = bnd(Yo[k], k).values.astype(float)
    for unit, yy in [('AutoMorph units (as reported)', y), ('912-grid units (width / Scale_resolution)', y/SR)]:
        b = wls(XA, yy, ana.patient_id.map(ones).values.astype(float))
        bs = np.array([wls(XA, yy, ana.patient_id.map(ws).fillna(0).values.astype(float)) for ws in W_REPS]); lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
        cc_ = X[COV].notna().all(1).values & ~np.isnan(yy); mu = float(np.nanmean(yy[cc_]))
        for j, cv in [(1, 'age10'), (6, 'nikon')]:
            RES.append({'target': k, 'unit': unit, 'covariate': cv, 'beta': b[j], 'lo': lo[j], 'hi': hi[j], 'ci_excl_0': bool(lo[j] > 0 or hi[j] < 0),
                        'pct_of_mean': 100*b[j]/mu, 'mean_width': mu})
RES = pd.DataFrame(RES); print('\n===== width coefficients in two units (uncorrected; complete cases; patient-clustered bootstrap 2,000) =====\n', RES.round(4).to_string(index=False))
print('mean width by camera, (AutoMorph units, 912-grid units), complete-case originals:')
for k in ['mean_width', 'arteriolar_width', 'venular_width']:
    y = bnd(Yo[k], k).values.astype(float); cc_ = X[COV].notna().all(1).values
    print(' ', k, {cam: (round(float(np.nanmean(y[cc_ & (ana.camera.values == cam)])), 2), round(float(np.nanmean((y/SR)[cc_ & (ana.camera.values == cam)])), 3)) for cam in sorted(ana.camera.unique())})
RES.to_csv(OUT/'width_scale_coefficients.csv', index=False)
# (c) experiment B crop stability
PC1 = gl('pc01_outputs')[0]; P4 = gl('pc04_outputs'); assert len(P4) == 2
c0 = rc(glob.glob(PC1+'/s1_chunk*/M0/crop_info.csv')); c0 = c0[c0.cond == 'P0'].drop_duplicates('image_id').set_index('image_id')
cc = rc([p for P in P4 for p in glob.glob(P+'/*/M0/crop_info.csv')]); cc = cc[cc.image_id.isin(c0.index) & (cc.cond != 'P0')].drop_duplicates(['image_id', 'cond']).copy()
cc['d_radius'] = cc.radius.values - c0.loc[cc.image_id, 'radius'].values
cc['sr_ratio'] = cc.Scale_resolution.values / c0.loc[cc.image_id, 'Scale_resolution'].values
cc['d_centre'] = np.hypot(cc.centre_w.values - c0.loc[cc.image_id, 'centre_w'].values, cc.centre_h.values - c0.loc[cc.image_id, 'centre_h'].values)
print('\nP0 copies with crop_info', len(c0), '| recoloured copies matched', len(cc))
print(cc.groupby('cond').agg(n=('d_radius', 'size'), share_radius_identical=('d_radius', lambda s: round(float((s == 0).mean()), 4)),
      median_abs_d_radius=('d_radius', lambda s: float(s.abs().median())), max_abs_d_radius=('d_radius', lambda s: float(s.abs().max())),
      sr_ratio_min=('sr_ratio', 'min'), sr_ratio_max=('sr_ratio', 'max'), max_centre_shift_px=('d_centre', 'max')).round(5).to_string())
po = co.reindex(c0.index)
print('P0 (re-encoded control) vs original crop: share radius identical', round(float((c0.radius.values == po.radius.values).mean()), 4),
      '| max |d radius|', float(np.nanmax(np.abs(c0.radius.values - po.radius.values))))
print('cell 3 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL4 = r'''# Cell 4 - FIVES: AutoMorph reject grade and appearance, adjusted for disease category (logistic regression)
P10 = gl('pc10_outputs')[0]; P3 = gl('pc03_outputs')[0]; CAL0 = json.load(open(PC1+'/calibration.json'))
D = pd.read_csv(P10+'/fives_c_per_image.csv', index_col=0)
QQ = pd.concat([pd.read_csv(p) for p in glob.glob(P3+'/chunk*/*.csv') if os.path.basename(p) != 'crop_info.csv' and 'Prediction' in pd.read_csv(p, nrows=1).columns], ignore_index=True)
QQ['uid'] = QQ.Name.astype(str).map(lambda n: os.path.basename(n).rsplit('.', 1)[0])
D['m1'] = QQ.drop_duplicates('uid').set_index('uid').Prediction.reindex(D.index)
D = D[D.m1.notna() & D.rps.notna() & D['L'].notna() & D.proj_E.notna()].copy(); D['reject'] = (D.m1 == 2).astype(float)
print('images', len(D), '| rejects', int(D.reject.sum()), '| by category', D.groupby('category').reject.agg(['sum', 'size']).astype(int).to_dict('index'))
CATS = [c for c in sorted(D.category.unique()) if c != 'N']; Cm = np.column_stack([(D.category == c).astype(float).values for c in CATS])
print('category reference: N (normal); dummies', CATS)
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
OR = []
for xn in ['rps', 'L', 'proj_E']:
    z = (D[xn].values - D[xn].mean())/D[xn].std(ddof=0)
    for adj, Xm in [('unadjusted', np.c_[np.ones(N), z]), ('adjusted for category', np.c_[np.ones(N), z, Cm])]:
        b = logit(Xm, y)[1]; bs = np.array([logit(Xm[j], y[j])[1] for j in REPS]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        OR.append({'appearance': xn, 'model': adj, 'OR_per_SD': np.exp(b), 'lo': np.exp(lo), 'hi': np.exp(hi), 'ci_excl_1': bool(lo > 0 or hi < 0), 'failed_reps': int(np.isnan(bs).sum())})
OR = pd.DataFrame(OR); print('\n===== reject (M1 = 2) on appearance per SD within FIVES: odds ratio, image bootstrap 95% CI =====\n', OR.round(3).to_string(index=False))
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
rr = sb[:, 2]/sb[:, 0]; dd = sb[:, 2] - sb[:, 0]
print('\ncategory-standardised reject probability by RPS tertile (low, mid, high):', [round(v, 3) for v in s0], '| 95% CI', [[round(a, 3), round(b_, 3)] for a, b_ in zip(ci[0], ci[1])])
print('high vs low: ratio', round(s0[2]/s0[0], 2), np.nanpercentile(rr, [2.5, 97.5]).round(2), '| difference', round(s0[2] - s0[0], 3), np.nanpercentile(dd, [2.5, 97.5]).round(3),
      '| failed reps', int(np.isnan(sb[:, 0]).sum()))
print('unadjusted reject share by RPS tertile:', [round(float(y[t == k].mean()), 3) for k in range(3)])
ct = D.assign(tert=pd.Categorical(np.array(['low', 'mid', 'high'])[t], ['low', 'mid', 'high'])).groupby(['category', 'tert'], observed=False).reject.agg(['sum', 'size'])
print('\nreject count / n by category x RPS tertile (descriptive):\n', (ct['sum'].astype(int).astype(str) + '/' + ct['size'].astype(int).astype(str)).unstack().to_string())
OR.to_csv(OUT/'fives_reject_or.csv', index=False)
print('cell 4 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL5 = r'''# Cell 5 - example figure on one FIVES image (CC BY 4.0): recolouring conditions (no noise; illustration) and AutoMorph vs manual
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
def get_fp():
    AM = WORK/'AutoMorph_m0'
    if not AM.exists():
        subprocess.run(['git','clone','--filter=blob:none','--sparse','https://github.com/rmaphoh/AutoMorph.git',str(AM)], capture_output=True, text=True)
        subprocess.run(['git','-C',str(AM),'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)
        subprocess.run(['git','-C',str(AM),'sparse-checkout','set','--no-cone','/M0_Preprocess/fundus_prep.py'], capture_output=True, text=True)
    sys.path.insert(0, str(AM/'M0_Preprocess')); import fundus_prep as FPm; return FPm
FP = get_fp()
F = pd.read_csv(P3+'/fives_files.csv'); F['uid'] = F.uid.astype(str)
if not os.path.exists(F.path.iloc[0]):
    root = gl('fundus-image-dataset-for-vessel-segmentation')[0]; fix = lambda p: os.path.join(root, *pathlib.Path(p).parts[-3:])
    F['path'] = F.path.map(fix); F['gt_path'] = F.gt_path.map(fix)
Nn = D[(D.category == 'N') & (D.m1 != 2) & D.dice.notna()]; uid = (Nn.rps - Nn.rps.median()).abs().idxmin(); r = F.set_index('uid').loc[uid]
print('example image', uid, r.file, '| RPS', round(float(D.at[uid, 'rps']), 2), '| L*', round(float(D.at[uid, 'L']), 1), '| Dice', round(float(D.at[uid, 'dice']), 3),
      '| sensitivity', round(float(D.at[uid, 'sens']), 3), '| M1 grade', int(D.at[uid, 'm1']))
img = FP.imread(r.path); gt = (np.array(Image.open(r.gt_path).convert('L')) > 127).astype(np.uint8)*255
crop, _, _, lab_, *_ = FP.process_without_gb(img.copy(), gt, [], [], [])
crop = np.ascontiguousarray(crop[..., :3]).astype(np.uint8); man = lab_ > 127
cdir = [c for c in glob.glob(P3+'/chunk*') if os.path.exists(f'{c}/M2/binary_vessel/raw_binary/{uid}.png')][0]
am = np.array(Image.open(f'{cdir}/M2/binary_vessel/raw_binary/{uid}.png').convert('L')) > 0
if man.shape != am.shape: man = np.array(Image.fromarray(man.astype(np.uint8)*255).resize(am.shape[::-1], Image.NEAREST)) > 0
if crop.shape[:2] != am.shape: crop = np.array(Image.fromarray(crop).resize(am.shape[::-1], Image.BICUBIC))
lin = R.srgb_to_linear(crop); fov = crop.mean(2) > 15
TE = np.exp(np.array(CAL0['E_logT'], float)); gE = float(R.luminance(lin*TE)[fov].mean()/R.luminance(lin)[fov].mean())
def rend(T):
    o = R.render(lin, T); o[~fov] = crop[~fov]; return o
P = [('Original (FIVES, normal)', crop), ('Pigmentation colour (E10)', rend(TE)), ('Darkening only (EG)', rend(np.full(3, gE))), ('Hue only (EH)', rend(TE/gE))]
ov = np.zeros(am.shape + (3,), np.uint8); ov[am & man] = (255, 255, 255); ov[man & ~am] = (230, 60, 60); ov[am & ~man] = (60, 140, 255)
P.append(('AutoMorph vs manual', ov))
fig, ax = plt.subplots(1, 5, figsize=(20, 4.6))
for a, (tt, im) in zip(ax, P): a.imshow(im); a.set_title(tt, fontsize=12); a.axis('off')
fig.text(0.5, 0.02, 'Overlay: white = both, red = manual only (missed by AutoMorph), blue = AutoMorph only. Recolouring shown without noise; experiment B used BRSET images.', ha='center', fontsize=10)
plt.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig(OUT/'fig_example_fives.png', dpi=200); print('E10 luminance factor on this image', round(gE, 3), '| figure saved', OUT/'fig_example_fives.png')
print('TOTAL minutes', round((time.time()-T_START)/60, 1))'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC11 - Paper C reviewer checks (CPU): width scale by camera, crop stability in B, FIVES reject grade adjusted for disease, example figure
Inputs: as PC08 (BRSET, brset-baseline, Paper B outputs incl. pb02v3 segmentation, pc01, pc04 x2, pc06, pc07) plus pc03-fives-gpu, pc10-c-fives-m3-cpu and FIVES.
Post hoc checks, plan logged before running. Aggregates only; BRSET per-image values stay on Kaggle (DUA).""")
code(c1); code(c2); code(CELL3); code(CELL4); code(CELL5)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc11_checks_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
