"""Builds notebooks/pc07_g_colour_cpu.ipynb: background colour statistics (median CIE Lab, mean linear RGB, frozen RPS, lightness,
E-direction chromatic projection) for every one of the 2,425 Paper B analysis originals, for experiment G (Amendment 4 item 4).
Masks: Paper B PB02v3 AutoMorph outputs (raw_binary vessel map, optic_disc_cup/raw). Image: AutoMorph M0 crop recomputed with
AutoMorph's own fundus_prep.process_without_gb (CPU), which PC03 showed reproduces the M0 image geometry exactly.
Validation: the 300 experiment-B images also have PC01 P0 colour statistics (re-encoded copy, AutoMorph M0 image); the two are compared.
Reuses PC01 cell 1 (analysis set, margins) and cell 2 (recolor module) verbatim."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc01 = json.load(open(ROOT/'notebooks'/'pc01_pilot_gpu.ipynb'))
s01 = [''.join(c['source']) for c in pc01['cells'] if c['cell_type'] == 'code']
c1 = s01[0].replace("OUT = WORK/'pc01_outputs'", "OUT = WORK/'pc07_outputs'")
assert c1 != s01[0]
cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC07 - Paper C experiment G inputs: background colour of all 2,425 BRSET analysis originals (CPU)
Inputs: BRSET, brset-baseline (index), Paper B feature outputs (as in PC01), pb02v3-segmentation-full-save-gpu output (masks), pc01-pilot-gpu output (frozen RPS PCA, E direction, P0 colour stats for validation).
Per-image values stay on Kaggle (BRSET DUA); only aggregates are printed.""")
code(c1)
code(s01[1])
code(r'''# Cell 3 - colour statistics for every analysis original (multiprocessing, 4 CPUs)
import multiprocessing as mp
from skimage.color import rgb2lab
src = WORK/'AutoMorph_src'
if not src.exists():
    r = subprocess.run(['git','clone','https://github.com/rmaphoh/AutoMorph.git',str(src)],capture_output=True,text=True); print('clone rc', r.returncode)
subprocess.run(['git','-C',str(src),'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)
sys.path.insert(0, str(src/'M0_Preprocess')); import fundus_prep as FP
PC1 = pathlib.Path(sorted(glob.glob('/kaggle/input/**/pc01_outputs', recursive=True))[0]); CAL0 = json.load(open(PC1/'calibration.json'))
P2 = sorted(glob.glob('/kaggle/input/**/pb02_outputs', recursive=True)); print('pb02_outputs dirs', P2)
loc = {}
for P in P2:
    for d in sorted(glob.glob(P+'/chunk*/M2/binary_vessel/raw_binary')):
        cdir = pathlib.Path(d).parents[2]
        for f in os.listdir(d): loc.setdefault(stem(f), cdir)
print('raw_binary masks found', len(loc), '| analysis originals covered', int(ana.image_id.isin(list(loc)).sum()), 'of', len(ana), flush=True)
def _mask(png, shape):
    m = np.array(Image.open(png).convert('L')) > 0
    if m.shape != shape: m = np.array(Image.fromarray(m.astype(np.uint8)*255).resize(shape[::-1], Image.NEAREST)) > 0; return m, 1
    return m, 0
def one(iid):
    try:
        cdir = loc.get(iid)
        if cdir is None: return {'image_id': iid, 'error': 'no mask'}
        img = FP.imread(os.path.join(IMAGES_DIR, iid + '.jpg'))
        r_img, *_ = FP.process_without_gb(img.copy(), np.zeros(img.shape[:2], np.uint8), [], [], [])
        u8 = np.ascontiguousarray(r_img[..., :3]).astype(np.uint8)
        ves, r1 = _mask(cdir/'M2/binary_vessel/raw_binary'/(iid+'.png'), u8.shape[:2]); disc, r2 = _mask(cdir/'M2/optic_disc_cup/raw'/(iid+'.png'), u8.shape[:2])
        bg = R.background_mask(u8, ves, disc) & (u8.mean(2) > 15); lin = R.srgb_to_linear(u8)
        Lm, am_, bm = R.median_lab(u8, bg); mu = lin[bg].mean(0)
        return {'image_id': iid, 'L': Lm, 'a': am_, 'b': bm, 'lin_r': mu[0], 'lin_g': mu[1], 'lin_b': mu[2], 'bg_frac': float(bg.mean()), 'mask_resized': r1 + r2, 'h': u8.shape[0], 'w': u8.shape[1]}
    except Exception as e:
        return {'image_id': iid, 'error': repr(e)[:200]}
t0 = time.time()
with mp.Pool(4) as pool: rows = pool.map(one, list(ana.image_id), chunksize=8)
G = pd.DataFrame(rows); print('colour rows', len(G), '| errors', int(G['error'].notna().sum()) if 'error' in G else 0, '| minutes', round((time.time()-t0)/60, 1), flush=True)
if 'error' in G and G['error'].notna().any(): print(G['error'].dropna().value_counts().head(5).to_string())
comp = np.array(CAL0['pca_components'][0]); pmean = np.array(CAL0['pca_mean'])
G['rps'] = (G[['a','b']].values - pmean) @ comp
lt = np.log(G[['lin_r','lin_g','lin_b']].values); u = np.array(CAL0['E_logT']); u = (u - u.mean())/np.linalg.norm(u - u.mean())
G['proj_E'] = (lt - lt.mean(1, keepdims=True)) @ u   # chromatic projection on the E direction (log background colour, mean removed)
G = G.merge(ana[['image_id','patient_id','camera']], on='image_id', how='left'); G['age'] = G.image_id.map(labels.set_index('image_id')['patient_age']).astype(float) if labels is not None else np.nan
G.to_csv(OUT/'g_colour.csv', index=False)   # per-image, stays on Kaggle
ok = G[G['L'].notna()]
print('L* mean/SD', round(ok.L.mean(), 2), round(ok.L.std(), 2), '| RPS mean/SD', round(ok.rps.mean(), 2), round(ok.rps.std(), 2), '| proj_E mean/SD', round(ok.proj_E.mean(), 4), round(ok.proj_E.std(), 4))
print('by camera:\n', ok.groupby('camera')[['L','a','b','rps','proj_E']].agg(['mean','std']).round(3).to_string())
print('correlations (Spearman):\n', ok[['L','rps','proj_E','age']].corr(method='spearman').round(3).to_string())
print('mask_resized counts', ok.mask_resized.value_counts().to_dict(), '| bg_frac median', round(ok.bg_frac.median(), 3))
# validation against PC01 P0 (300 experiment-B images; P0 = JPEG q95 4:4:4 re-encode segmented by AutoMorph in PC01)
cs = pd.read_csv(PC1/'colour_stats.csv'); cs = cs[(cs.cond == 'P0') & cs['L'].notna()].drop_duplicates('image_id').set_index('image_id')
v = ok.set_index('image_id').join(cs[['L','a','b','lin_r','lin_g','lin_b']], rsuffix='_p0', how='inner')
print('validation vs PC01 P0: n', len(v), {c: (round(float(np.median(np.abs(v[c]-v[c+'_p0']))), 4), round(float(np.corrcoef(v[c], v[c+'_p0'])[0, 1]), 4)) for c in ['L','a','b','lin_r','lin_g','lin_b']}, '(median abs diff, Pearson r)')
shutil.rmtree(src, ignore_errors=True); print('TOTAL minutes', round((time.time()-T_START)/60, 1))''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc07_g_colour_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
