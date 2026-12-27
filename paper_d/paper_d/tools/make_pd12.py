"""Builds notebooks/pd12_r2_check_gpu.ipynb: R2 check, the full AutoMorph pipeline on 20 images with and without a resolution file (protocol Section 6)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = lambda f: [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/f))['cells'] if c['cell_type'] == 'code']
seg, m3 = cells('pd02_r1_gpu.ipynb'), cells('pd06_r1_features_0_cpu.ipynb')
C1 = r'''# Setup: 4 images from each calibrated camera and image-size group of the Paper 1 set
import os, sys, io, ast, glob, json, time, shutil, subprocess, pathlib, threading, queue, traceback
import numpy as np, pandas as pd, cv2
from PIL import Image
from skimage import io as skio, measure
from skimage.morphology import remove_small_objects
T_START = time.time(); BUDGET_S = 2*3600
INP = '/kaggle/input'; WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pd12_outputs'; OUT.mkdir(exist_ok=True)
def find(name):
    for root, dirs, _ in os.walk(INP):
        if name in dirs: return os.path.join(root, name)
        dirs[:] = [d for d in dirs if d != 'fundus_photos' and not d.startswith('chunk')]
    raise FileNotFoundError(name)
IMAGES_DIR = find('fundus_photos'); FRZ = pathlib.Path(find('pd01_outputs')); frz = json.load(open(FRZ/'freeze.json')); PX = {g['grp']: g['px_mm'] for g in frz['groups'] if g['rule'] == 'disc'}
P1 = pd.read_csv(FRZ/'paper1_set.csv'); S = P1[P1.grp.isin(PX)].groupby('grp').sample(n=4, random_state=2027).reset_index(drop=True); assert len(S) == 20
print('images', len(S), S.groupby('grp').size().to_dict(), '| pixel sizes (mm)', {k: round(v, 5) for k, v in PX.items()}, flush=True)
'''
i, j = seg[2].index('SKIP = ('), seg[2].index('def run_tasks(')
run = seg[2][i:j].replace("def run_chunk(am, gpu, items, cdir):", "def run_chunk(am, gpu, items, cdir, px=None):")
a, b = "    for iid, cond in items: (img/f'{iid}__{cond}.jpg').write_bytes(make_copy(iid, cond))\n", "cwd=am, capture_output=True, check=True)\n"
assert run.count(a) == 1 and run.count(b) == 1
run = run.replace(a, "    for iid in items: shutil.copy(os.path.join(IMAGES_DIR, iid + '.jpg'), img/f'{iid}.jpg')\n").replace(b, b + "    if px is not None: r = pd.read_csv(am/'resolution_information.csv'); r['res'] = r.fundus.map(lambda n: px[n.rsplit('.', 1)[0]]); assert r.res.notna().all(); r.to_csv(am/'resolution_information.csv', index=False)\n")
C3 = '# Segmentation, twice on the same GPU: default pixel size, then the frozen pixel size of each group\n' + run + r'''WHERE = dict(zip(S.image_id, S.grp.map(PX))); am = WORKERS[0][1]
for name, px in (('default', None), ('calibrated', WHERE)): t = time.time(); print(name, run_chunk(am, 0, list(S.image_id), OUT/name, px), '| s', round(time.time() - t, 1), flush=True)
'''
k = m3[0].index("_src = open("); setup = m3[0][k:]
C4 = "# Feature code of AutoMorph, as in pd06\nAM = str(src)\ndef n_files(p): return len(os.listdir(p)) if os.path.isdir(p) else 0\nLEAD = 'M2/binary_vessel/macular_centred_binary_skeleton'\n" + setup
C5 = m3[1].replace('io.imread', 'skio.imread').replace('io.imsave', 'skio.imsave')
C6 = r'''# Comparison
R = {}
for name in ('default', 'calibrated'): info, m = process_chunk(str(OUT/name), f'/kaggle/working/m3/{name}'); print(name, info, flush=True); m['image_id'] = m.Name.map(lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]); R[name] = m.drop_duplicates('image_id').set_index('image_id')
A, B = R['default'].reindex(S.image_id), R['calibrated'].reindex(S.image_id); f = S.set_index('image_id').grp.map(PX)/.008; rows = []
crop = {n: pd.read_csv(OUT/n/'M0/crop_info.csv').assign(image_id=lambda t: t.Name.str.rsplit('.', n=1).str[0]).set_index('image_id').Scale_resolution.reindex(S.image_id) for n in R}
def add(label, a, b, factor):
    a, b = pd.to_numeric(a, errors='coerce'), pd.to_numeric(b, errors='coerce'); ok = a.notna() & b.notna(); d = (b[ok]/(a[ok]*(factor[ok] if factor is not None else 1)) - 1).abs()
    rows.append({'quantity': label, 'scaled by pixel size': factor is not None, 'pairs': int(ok.sum()), 'missing in one run only': int((a.notna() != b.notna()).sum()), 'max relative difference': d.max()})
add('Scale_resolution', crop['default'], crop['calibrated'], f)
for c in ('Average_width', 'Artery_Average_width', 'Vein_Average_width', 'CRAE_Knudtson_zone_b', 'CRVE_Knudtson_zone_b'): add(c, A[c], B[c], f)
for c in ('Vessel_density', 'Fractal_dimension'): add(c, A[c], B[c], None)
T = pd.DataFrame(rows); T.to_csv(OUT/'r2_check.csv', index=False); print(T.to_string(index=False, float_format=lambda x: f'{x:.3g}'))
same = {}
for sub in ('M2/binary_vessel/resize_binary', 'M2/artery_vein/resized', 'M2/optic_disc_cup/raw'):
    p, q = OUT/'default'/sub, OUT/'calibrated'/sub; same[sub] = sum(np.array_equal(np.array(Image.open(p/x)), np.array(Image.open(q/x))) for x in os.listdir(p) if (q/x).exists())
print('identical masks in both runs, of 20:', same); worst = T['max relative difference'].max(); print('largest relative difference %.3g | limit 1e-6 | %s' % (worst, 'passed' if worst < 1e-6 and (T['missing in one run only'] == 0).all() else 'NOT passed'))
for _, d in WORKERS: shutil.rmtree(d, ignore_errors=True)
shutil.rmtree(src, ignore_errors=True); shutil.rmtree('/kaggle/working/m3', ignore_errors=True); print('minutes', round((time.time() - T_START)/60, 1))
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.rstrip('\n').splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd12: R2 check of the pixel-size calibration (GPU T4 x2, internet on)\n', 'Runs AutoMorph twice on 20 images, with the default pixel size and with a resolution file. Prints group results only.']}] + [code(c) for c in (C1, seg[1], C3, C4, C5, C6)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT/'notebooks'/'pd12_r2_check_gpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
