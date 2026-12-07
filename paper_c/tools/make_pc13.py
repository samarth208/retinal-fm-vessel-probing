"""Builds notebooks/pc13_g_transfer_no_lowres_cpu.ipynb (POST HOC; plan logged before running).
The PC09 transfer analysis (pre-registered experiment G model + post hoc transfer scenarios) repeated, unchanged, except that the 63 BRSET
images of original size 951x874 are excluded from every G model (sensitivity model and associations). Reason: PC12 showed these
low-resolution images from young patients drive the age and diabetes width coefficients in both width units (AutoMorph's default scale
is about 0.30 of the main Canon group for them). Widths stay in AutoMorph units, as pre-registered. Aggregates only (BRSET DUA)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
nb9 = json.load(open(ROOT/'notebooks'/'pc09_g_transfer_cpu.ipynb'))
c1 = ''.join(nb9['cells'][1]['source']).replace("OUT = WORK/'pc09_outputs'", "OUT = WORK/'pc13_outputs'")
c2 = ''.join(nb9['cells'][2]['source'])
anchor = "LAMS = [0.0, 0.04, 0.10, 0.20, 1.0]"
assert c1.count("pc13_outputs") == 1 and c2.count(anchor) == 1
EXCL = r'''# ---- PC13: exclude the 951x874 images (PC12) from every G model; everything else as PC09 ----
def _isz(iid):
    try:
        with Image.open(os.path.join(IMAGES_DIR, iid + '.jpg')) as im: return '%dx%d' % im.size
    except Exception: return 'NA'
SZ = np.array([_isz(i) for i in ana.image_id]); SMALL = set(ana.image_id[SZ == '951x874'])
nB_small = int(pd.Series(D.image_id.unique()).isin(SMALL).sum())
print('PC13 exclusion: 951x874 images', len(SMALL), '| in the experiment-B sample', nB_small, '| complete-case originals before', int(X[COV].notna().all(1).sum()),
      '| complete cases among them', int((X[COV].notna().all(1).values & np.isin(ana.image_id.values, list(SMALL))).sum()))
for k in PRIMK: Y.loc[Y.index.isin(SMALL), k] = np.nan
D = D[~D.image_id.isin(SMALL)].reset_index(drop=True)
print('after exclusion: sensitivity rows', len(D), '| originals with target values', {k: int(Y[k].notna().sum()) for k in PRIMK})
'''
c2 = c2.replace(anchor, EXCL + anchor).replace("# Cell 2 - POST HOC transfer-adjusted sensitivity analysis for experiment G (setup identical to PC08)",
                                              "# Cell 2 - PC09 analysis repeated without the 951x874 images (POST HOC, PC13)")
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# PC13 - Paper C experiment G without the 63 low-resolution (951x874) images (POST HOC, CPU)\nPC09 unchanged except one documented exclusion (PC12). Widths in AutoMorph units as pre-registered. Inputs identical to PC08/PC09. Aggregates only."},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c1},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c2}]
nb = {"cells": cells, "metadata": nb9['metadata'], "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc13_g_transfer_no_lowres_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
