"""Builds notebooks/pc12_scale_checks_cpu.ipynb (POST HOC, follows PC11b; plan logged before running). Three checks only, each needed to
support a statement the paper will make about experiment G or C:
Cell 1: PC07 cell 1 verbatim (analysis set, margins, labels), OUT = pc12_outputs.
Cell 2 (which width unit is defensible): optic disc equivalent diameter relative to the field-of-view diameter, from AutoMorph's own disc
  masks for the 2,425 originals (pb02v3 outputs), by camera x original image size (all groups listed, so the table accounts for every image).
  Age- and sex-adjusted difference of each group from the largest Canon group (Canon 2984x2304; fallback: largest group), patient-clustered bootstrap 2,000, seed 11.
  Reading fixed now: a group mean within 0.90-1.10 of the reference supports the same field of view (standardized-grid width comparable);
  outside that range indicates a different field, magnification or cropping. Masks with zero area or relative diameter outside 0.04-0.40 are
  counted and excluded.
Cell 3 (does image resolution explain the reversal): uncorrected width associations (PC08 covariates, complete cases, patient bootstrap
  2,000 seed 11) in AutoMorph units and standardized-grid units, (a) all images, (b) excluding the 951x874 images, (c) all images adjusted
  for image-size group. Also prints how many 951x874 images are in the complete-case set.
Cell 4 (experiment C): spread of Scale_resolution across the 800 FIVES images and its Spearman correlation with RPS and L*.
Aggregates only (BRSET DUA)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc07 = json.load(open(ROOT/'notebooks'/'pc07_g_colour_cpu.ipynb'))
c1 = [''.join(c['source']) for c in pc07['cells'] if c['cell_type'] == 'code'][0].replace("OUT = WORK/'pc07_outputs'", "OUT = WORK/'pc12_outputs'")

CELL2 = r'''# Cell 2 - optic disc diameter relative to the field of view, by camera and original image size
INP = '/kaggle/input'; pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def gl(pat):
    r = sorted(glob.glob(f'{INP}/**/{pat}', recursive=True)); print(pat, len(r), r[:3]); return r
def rc(paths):
    t = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True); t['image_id'] = t.Name.map(base_id); t['cond'] = t.Name.map(variant); return t
P2 = gl('pb02_outputs')
CO = rc([p for P in P2 for p in glob.glob(P+'/chunk*/M0/crop_info.csv')]); co = CO[CO.cond == 'orig'].drop_duplicates('image_id').set_index('image_id').reindex(ana.image_id)
dloc = {}
for P in P2:
    for d in sorted(glob.glob(P+'/chunk*/M2/optic_disc_cup/raw')):
        for f_ in os.listdir(d): dloc.setdefault(stem(f_), os.path.join(d, f_))
def isz(iid):
    try:
        with Image.open(os.path.join(IMAGES_DIR, iid + '.jpg')) as im: return '%dx%d' % im.size
    except Exception: return 'NA'
def disc(iid):
    p = dloc.get(iid)
    if p is None: return np.nan, np.nan
    m = np.array(Image.open(p).convert('L')) > 0; return float(m.sum()), float(max(m.shape))
rows = []
for iid in ana.image_id:
    A, side = disc(iid); rows.append((A, side))
lab = labels.set_index('image_id')
DD = pd.DataFrame({'image_id': ana.image_id.values, 'patient_id': ana.patient_id.values, 'camera': ana.camera.values, 'size': [isz(i) for i in ana.image_id],
                   'area': [r[0] for r in rows], 'side': [r[1] for r in rows], 'radius': co.radius.values, 'SR': co.Scale_resolution.values,
                   'age10': pd.to_numeric(ana.image_id.map(lab['patient_age']), errors='coerce').values/10,
                   'female': (pd.to_numeric(ana.image_id.map(lab['patient_sex']), errors='coerce') == 2).astype(float).values})
DD['grp'] = DD.camera.str.split().str[0] + ' ' + DD['size']
DD['d_rel'] = 2*np.sqrt(DD.area/np.pi)/DD.side
DD['valid'] = (DD.area > 0) & DD.d_rel.between(0.04, 0.40)
print('disc masks found', int(DD.area.notna().sum()), 'of', len(DD), '| zero area', int((DD.area == 0).sum()), '| relative diameter outside 0.04-0.40', int((DD.area > 0).sum() - DD.valid.sum()),
      '| mask side vs 2 x crop radius, median ratio', round(float(np.nanmedian(DD.side/(2*DD.radius))), 4))
q = lambda s: f'{s.median():.4f} [{s.quantile(.25):.4f}, {s.quantile(.75):.4f}]'
print('\nall camera x image-size groups (every image accounted for):')
print(DD.groupby('grp').agg(n=('image_id', 'size'), n_valid_disc=('valid', 'sum'), n_age=('age10', 'count'), mean_age=('age10', lambda s: round(10*s.mean(), 1)),
      mean_SR=('SR', 'mean')).round(3).to_string(), '\n total', len(DD))
V = DD[DD.valid]
print('\nrelative disc diameter (disc / field-of-view diameter), median [IQR], and x 912:')
for g, s in V.groupby('grp'): print(f'  {g}: n {len(s)} | {q(s.d_rel)} | x912 {s.d_rel.median()*912:.1f}')
REF = 'Canon 2984x2304' if (V.grp == 'Canon 2984x2304').sum() >= 5 else V.grp.value_counts().idxmax(); print('reference group', REF); G_ = sorted(g for g in V.grp.unique() if g != REF and (V.grp == g).sum() >= 5)
W = V[V.age10.notna()].reset_index(drop=True)
Xd = np.c_[np.ones(len(W)), np.column_stack([(W.grp == g).astype(float) for g in G_]), W.age10.values, W.female.values]; yd = W.d_rel.values
up = W.patient_id.unique(); rg = np.random.default_rng(11); RP = [pd.Series(rg.choice(up, len(up))).value_counts() for _ in range(2000)]
def wfit(w):
    ok = w > 0; sw = np.sqrt(w[ok]); return np.linalg.lstsq(Xd[ok]*sw[:, None], yd[ok]*sw, rcond=None)[0]
b0 = wfit(np.ones(len(W))); bs = np.array([wfit(W.patient_id.map(ws).fillna(0).values.astype(float)) for ws in RP])
ref_mean = float(b0[0] + b0[-2]*W.age10.mean() + b0[-1]*W.female.mean())
print(f'\nage- and sex-adjusted difference from {REF} (relative diameter; patient bootstrap 2,000), reference adjusted mean {ref_mean:.4f}:')
for j, g in enumerate(G_, start=1):
    lo, hi = np.percentile(bs[:, j], [2.5, 97.5]); ratio = (ref_mean + b0[j])/ref_mean
    rr = (ref_mean + bs[:, j])/ref_mean; rlo, rhi = np.percentile(rr, [2.5, 97.5])
    print(f'  {g}: n {(W.grp == g).sum()} | diff {b0[j]:+.4f} [{lo:+.4f}, {hi:+.4f}] | ratio {ratio:.3f} [{rlo:.3f}, {rhi:.3f}] | pre-specified reading:',
          'same field supported (0.90-1.10)' if 0.90 <= ratio <= 1.10 else 'different field / magnification / cropping')
DD.drop(columns=['patient_id']).groupby('grp').d_rel.describe().to_csv(OUT/'disc_rel_by_group.csv')
print('cell 2 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL3 = r'''# Cell 3 - do original image size / Scale_resolution explain the reversed width associations? (uncorrected models, two units)
ids = ana.image_id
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
COV = ['age10','female','diabetes','any_dr','hypertension','nikon']; cc = X[COV].notna().all(1).values
small = (DD['size'] == '951x874').values
print('complete-case originals', int(cc.sum()), '(PC08: 1212) | 951x874 images', int(small.sum()), '| of these in the complete-case set', int((small & cc).sum()))
def bnd(v, k):
    lo, hi = MARG[k]['bounds']; v = pd.to_numeric(v, errors='coerce').replace(-1, np.nan); return v.where((v >= lo) & (v <= hi))
SR = DD.SR.values.astype(float)
GRP = [g for g in sorted(DD.grp.unique()) if g != REF and (DD.grp[cc] == g).sum() >= 5]
GD = np.column_stack([(DD.grp == g).astype(float).values for g in GRP])
up_ = np.unique(ana.patient_id.values); rg = np.random.default_rng(11); WR = [pd.Series(rg.choice(up_, len(up_))).value_counts() for _ in range(2000)]
def wls(Xm, y, w):
    ok = ~np.isnan(Xm).any(1) & ~np.isnan(y) & (w > 0); sw = np.sqrt(w[ok]); return np.linalg.lstsq(Xm[ok]*sw[:, None], y[ok]*sw, rcond=None)[0]
RES = []
for k in ['mean_width', 'arteriolar_width', 'venular_width']:
    y0 = bnd(Yo[k], k).values.astype(float)
    for unit, y in [('AutoMorph units', y0), ('standardized-grid units', y0/SR)]:
        for model, XA, keep in [('all images', np.c_[np.ones(len(X)), X[COV].values], np.ones(len(X), bool)),
                                ('excluding 951x874', np.c_[np.ones(len(X)), X[COV].values], ~small),
                                ('adjusted for image-size group', np.c_[np.ones(len(X)), X[COV].values, GD], np.ones(len(X), bool))]:
            yy = np.where(keep, y, np.nan); w1 = np.ones(len(X))
            b = wls(XA, yy, w1); bs = np.array([wls(XA, yy, ana.patient_id.map(ws).fillna(0).values.astype(float)) for ws in WR])
            n = int((~np.isnan(XA).any(1) & ~np.isnan(yy)).sum()); mu = float(np.nanmean(yy[~np.isnan(XA).any(1)]))
            for j, cv in enumerate(COV, start=1):
                lo, hi = np.nanpercentile(bs[:, j], [2.5, 97.5])
                RES.append({'target': k, 'unit': unit, 'model': model, 'n': n, 'covariate': cv, 'beta': b[j], 'lo': lo, 'hi': hi, 'pct_of_mean': 100*b[j]/mu, 'ci_excl_0': bool(lo > 0 or hi < 0)})
    print(k, 'done', round((time.time()-T_START)/60, 1), 'min', flush=True)
RES = pd.DataFrame(RES)
print('\n===== width associations by unit and model (uncorrected; patient-clustered bootstrap 2,000, seed 11) =====')
print(RES[RES.covariate.isin(['age10', 'diabetes', 'female', 'nikon'])].round(4).to_string(index=False))
print('image-size groups used as indicators (reference', REF + '):', GRP)
RES.to_csv(OUT/'width_assoc_scale_models.csv', index=False); print('cell 3 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL4 = r'''# Cell 4 - experiment C: how much does Scale_resolution vary across FIVES images?
P3 = gl('pc03_outputs')[0]; P10 = gl('pc10_outputs')[0]
FC = pd.concat([pd.read_csv(p) for p in glob.glob(P3+'/chunk*/crop_info.csv')], ignore_index=True)
FC['uid'] = FC.Name.astype(str).map(lambda n: os.path.basename(n).rsplit('.', 1)[0]); FC = FC.drop_duplicates('uid').set_index('uid')
Dc = pd.read_csv(P10+'/fives_c_per_image.csv', index_col=0); s = FC.Scale_resolution.reindex(Dc.index)
print('FIVES images with crop info', int(s.notna().sum()), 'of', len(Dc), '| Scale_resolution median', round(float(s.median()), 3), 'IQR', s.quantile([.25, .75]).round(3).tolist(),
      'min', round(float(s.min()), 3), 'max', round(float(s.max()), 3), '| CV %', round(100*float(s.std()/s.mean()), 2))
print('Spearman Scale_resolution vs RPS', round(float(s.corr(Dc.rps, method='spearman')), 3), '| vs L*', round(float(s.corr(Dc['L'], method='spearman')), 3))
print('TOTAL minutes', round((time.time()-T_START)/60, 1))'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC12 - Paper C (POST HOC): width-scale checks (CPU)
(1) optic disc size relative to the field of view by camera and image size; (2) width associations excluding the 951x874 images and adjusted for
image-size group, in AutoMorph and standardized-grid units; (3) Scale_resolution spread in FIVES. Inputs as PC11. Aggregates only (BRSET DUA).""")
code(c1); code(CELL2); code(CELL3); code(CELL4)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc12_scale_checks_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
