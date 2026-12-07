"""Builds notebooks/pc11b_scale_free_cpu.ipynb (POST HOC, follows PC11; plan logged before running).
AutoMorph widths = (area / skeleton length on the 912 grid) x Scale_resolution, Scale_resolution = 8 um x 2 x crop radius / 912, and the
crop radius changes between a recoloured copy and its P0 (PC11). Scale-free width = width / Scale_resolution of the same image (912-grid units).
Cell 1: PC07 cell 1 verbatim (OUT pc11b_outputs). Cell 2: PC08 setup verbatim (colour changes, deltas, covariates, bootstrap machinery).
Cell 3 (experiment B): per condition, mean crop-scale ratio copy/P0 and, for the three widths, the delta as reported and the scale-corrected delta
  w_copy x SR_P0 / SR_copy - w_P0 (scale-free, expressed in AutoMorph units at the P0 scale, so the pre-registered m_rep applies). Same bounds,
  classification rule (95% CI within +-m_rep = robust; Holm p < 0.05 and |mean| > m_rep = sensitive), image bootstrap 2,000 seed 11 (300 images
  from 300 patients), H-AV and H-pig recomputed with the corrected widths (VD and FD unchanged: scale-free).
Cell 4 (experiment G): the three widths in 912-grid units for originals and copies (each value divided by its own Scale_resolution), then the
  PC09 analysis verbatim (sensitivity model, uncorrected, hue only, partial, full transfer, empirical lambda; same patient bootstrap).
Cell 5: Canon/Nikon image size and Scale_resolution vs age (descriptive) to test why the age coefficient changes sign between units.
Aggregates only (BRSET DUA)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc07 = json.load(open(ROOT/'notebooks'/'pc07_g_colour_cpu.ipynb'))
c1 = [''.join(c['source']) for c in pc07['cells'] if c['cell_type'] == 'code'][0].replace("OUT = WORK/'pc07_outputs'", "OUT = WORK/'pc11b_outputs'")
s08 = (ROOT/'tools'/'make_pc08.py').read_text()
cell2_08 = s08[s08.index("CELL2 = r'''")+len("CELL2 = r'''"):s08.index("'''\ncells = []")]
setup = cell2_08[:cell2_08.index("SENS, ASSOC, TERT = [], [], []")].replace("# Cell 2 - experiment G analysis (aggregates only)", "# Cell 2 - setup identical to PC08 (colour changes, deltas, covariates, bootstrap machinery)")
s09 = (ROOT/'tools'/'make_pc09.py').read_text()
NEW09 = s09[s09.index("NEW = r'''")+len("NEW = r'''"):]; NEW09 = NEW09[:NEW09.index("'''")]
assert 'LAMS = [0.0, 0.04, 0.10, 0.20, 1.0]' in NEW09 and 'SENS, ASSOC' not in setup.split('\n')[-1]

CELL3 = r'''# Cell 3 - experiment B: crop-scale change per condition and scale-corrected width deltas
def rc(paths):
    t = [pd.read_csv(p) for p in paths]; t = pd.concat(t, ignore_index=True)
    t['image_id'] = t.Name.map(base_id); t['cond'] = t.Name.map(variant); return t.drop_duplicates(['image_id', 'cond'])
P2 = gl('pb02_outputs')
CR = pd.concat([rc(glob.glob(str(PC1)+'/s1_chunk*/M0/crop_info.csv')), rc([p for P in P4 for p in glob.glob(P+'/*/M0/crop_info.csv')]),
                rc([p for P in P2 for p in glob.glob(P+'/chunk*/M0/crop_info.csv')])], ignore_index=True)
CR = CR[CR.cond.isin(['P0', 'orig'] + SENS_CONDS)].drop_duplicates(['image_id', 'cond'])
SRP = CR.pivot(index='image_id', columns='cond', values='Scale_resolution')
WK = ['mean_width', 'arteriolar_width', 'venular_width']
Bid = sorted(set(f.image_id) & set(SRP.index)); nB = len(Bid); print('experiment-B images with features and crop info', nB)
WB = {k: f.pivot(index='image_id', columns='cond', values=PRIM[k]).apply(lambda s: bnd(s, k)).reindex(Bid) for k in PRIMK}
SRB = SRP.reindex(Bid)
rg = np.random.default_rng(11); RB = [rg.integers(0, nB, nB) for _ in range(2000)]
def mci(v):
    v = np.asarray(v, float); m = np.nanmean(v); bs = np.array([np.nanmean(v[j]) for j in RB]); lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    p = 2*min(np.mean(bs <= 0), np.mean(bs >= 0)); return m, lo, hi, min(p, 1.0), bs
ratio = {c: (SRB[c]/SRB['P0']).values for c in SENS_CONDS}
print('\ncrop-scale ratio copy/P0 by condition (mean [95% CI], share != 1):')
for c in SENS_CONDS:
    m, lo, hi, _, _ = mci(ratio[c] - 1); print(f'  {c}: mean ratio - 1 = {m:+.5f} [{lo:+.5f}, {hi:+.5f}] | share != 1 {np.mean(np.abs(ratio[c]-1) > 1e-12):.3f}')
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps)-r)*ps[i])); adj[i] = run
    return adj
ROWS = []; DB = {}
for cnd in SENS_CONDS:
    res = []
    for k in PRIMK:
        w = WB[k]; raw = (w[cnd] - w['P0']).values
        cor = (w[cnd]*SRB['P0']/SRB[cnd] - w['P0']).values if k in WK else raw
        for ver, d in [('as reported', raw), ('scale-corrected', cor)]:
            m, lo, hi, p, bs = mci(d); DB[(cnd, k, ver)] = (d, bs); res.append({'cond': cnd, 'target': k, 'version': ver, 'n': int(np.sum(~np.isnan(d))), 'mean_delta': m, 'lo': lo, 'hi': hi, 'p_boot': p})
    R_ = pd.DataFrame(res)
    for ver in ['as reported', 'scale-corrected']:
        s = R_.version == ver; R_.loc[s, 'p_holm'] = holm(R_.loc[s, 'p_boot'].values)
    mr = R_.target.map(lambda k: MARG[k]['m_rep']); R_['m_rep'] = mr; R_['delta_sd_between'] = R_.mean_delta / R_.target.map(lambda k: MARG[k]['sd_between'])
    R_['class'] = np.where((R_.lo > -mr) & (R_.hi < mr), 'robust', np.where((R_.p_holm < 0.05) & (R_.mean_delta.abs() > mr), 'sensitive', 'inconclusive'))
    ROWS.append(R_)
RB_ = pd.concat(ROWS, ignore_index=True)
print('\n===== experiment B, widths as reported vs scale-corrected (image bootstrap 2,000, seed 11; Holm across 5 primary targets) =====')
print(RB_[RB_.target.isin(WK)].round(4).to_string(index=False))
def hpig(ver):
    av, bi = ['arteriolar_width', 'venular_width'], ['vessel_density', 'fractal_dimension', 'mean_width']
    def stat(idx):
        g = lambda k: np.nanmean(np.abs(DB[('E10', k, ver)][0][idx]))/MARG[k]['m_rep']
        return np.mean([g(k) for k in av]) - np.mean([g(k) for k in bi])
    s0 = stat(np.arange(nB)); bs = np.array([stat(j) for j in RB]); return s0, np.nanpercentile(bs, [2.5, 97.5])
for ver in ['as reported', 'scale-corrected']:
    s = RB_[(RB_.version == ver)]; hav = bool(((s.cond == 'EG') & s.target.isin(['arteriolar_width', 'venular_width']) & (s['class'] == 'sensitive')).any())
    hbin = bool(s[s.cond.isin(['EG', 'EH']) & s.target.isin(['vessel_density', 'fractal_dimension', 'mean_width'])]['class'].eq('robust').all())
    hp, hci = hpig(ver); print(f'{ver}: H-bin {hbin} | H-AV {hav} | H-pig {hp:.3f} [{hci[0]:.3f}, {hci[1]:.3f}]')
for ver in ['as reported', 'scale-corrected']:
    sl = {}
    for k in ['arteriolar_width', 'venular_width']:
        X3 = np.concatenate([np.full(nB, s_) for s_ in (1, 2, 3)]); Y3 = np.concatenate([DB[(c, k, ver)][0] for c in ('E05', 'E10', 'E15')]); ok = ~np.isnan(Y3)
        sl[k] = round(float(np.polyfit(X3[ok], Y3[ok], 1)[0]), 3)
    print(f'dose slope per 0.5x step ({ver}):', sl)
RB_.to_csv(OUT/'b_scale_corrected.csv', index=False); print('cell 3 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL4 = r'''# Cell 4 - experiment G with widths in 912-grid units (each value / its own Scale_resolution), then the PC09 analysis verbatim
SRO = SRP['orig'].reindex(ana.image_id).values.astype(float); print('originals with Scale_resolution', int(np.isfinite(SRO).sum()), 'of', len(ana))
for k in WK:
    w = f.pivot(index='image_id', columns='cond', values=PRIM[k]).apply(lambda s: bnd(s, k)); s_ = SRP.reindex(index=w.index, columns=w.columns); w912 = w / s_
    D[k] = [w912.at[i, cnd] - w912.at[i, 'P0'] if (i in w912.index and cnd in w912.columns) else np.nan for i, cnd in zip(D.image_id, D.cond)]
    Y[k] = bnd(Yo[k], k).values / SRO
PRIMK = WK; print('targets in 912-grid units:', PRIMK, '| mean original width (912 units):', {k: round(float(np.nanmean(Y[k])), 4) for k in WK})
MARG = {k: ({**MARG[k], 'm_rep': MARG[k]['m_rep']/float(np.nanmedian(SRO)), 'sd_between': float(np.nanstd(Y[k]))} if k in WK else MARG[k]) for k in MARG}
print('note: m_rep and sd_between rescaled to 912 units for the printed ratios only (m_rep / median Scale_resolution; SD of the 912-unit widths)')
''' + NEW09 + r'''
print('cell 4 minutes', round((time.time()-T_START)/60, 1), flush=True)'''

CELL5 = r'''# Cell 5 - why does the age coefficient change sign? image size / Scale_resolution vs age (descriptive)
def isz(iid):
    try:
        with Image.open(os.path.join(IMAGES_DIR, iid + '.jpg')) as im: return '%dx%d' % im.size
    except Exception: return 'NA'
Z = pd.DataFrame({'camera': ana.camera.values, 'size': [isz(i) for i in ana.image_id], 'SR': SRO, 'age': X['age10'].values*10})
print('age by camera and image size (n, mean age, SD, mean Scale_resolution):')
print(Z.groupby(['camera', 'size']).agg(n=('age', 'size'), n_age=('age', 'count'), mean_age=('age', 'mean'), sd_age=('age', 'std'), mean_SR=('SR', 'mean')).query('n >= 5').round(2).to_string())
for cam, g in Z.groupby('camera'):
    ok = g.age.notna() & g.SR.notna(); print(f'{cam}: Spearman age vs Scale_resolution {g.loc[ok, "age"].corr(g.loc[ok, "SR"], method="spearman"):.3f} (n {int(ok.sum())})')
print('TOTAL minutes', round((time.time()-T_START)/60, 1))'''

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC11b - Paper C (POST HOC): experiment B and G widths in scale-free units (CPU)
AutoMorph widths are multiplied by Scale_resolution (8 um x 2 x crop radius / 912), which differs between images and between a recoloured copy and its control.
This notebook repeats the width analyses with that scaling removed. Inputs as PC08. Aggregates only (BRSET DUA).""")
code(c1); code(setup); code(CELL3); code(CELL4); code(CELL5)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc11b_scale_free_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
