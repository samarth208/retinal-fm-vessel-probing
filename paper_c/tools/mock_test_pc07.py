"""Mock test of PC07 cell 3 on synthetic originals + synthetic PB02v3-style masks; AutoMorph clone replaced by the local fundus_prep copy."""
import json, sys, pathlib, tempfile, numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(sys.argv[1]); AMDIR = sys.argv[2]
src = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks/pc07_g_colour_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); IMG = tmp/'fundus_photos'; IMG.mkdir(); PC1 = tmp/'input/pc01_outputs'; PC1.mkdir(parents=True)
import importlib.util; spec = importlib.util.spec_from_file_location('R', ROOT/'tools/recolor.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
rng = np.random.default_rng(0); N = 40; H, W = 300, 360
yy, xx = np.mgrid[:H, :W]; fov = np.hypot(yy-H/2, xx-W/2) < 140
ids = [f'img{i:05d}' for i in range(N)]; rows = []
for k, iid in enumerate(ids):
    base = np.array([0.30, 0.10, 0.035])*np.exp(rng.normal(0, 0.2))
    lin = np.zeros((H, W, 3)) + base; lin[~fov] = 0
    Image.fromarray(R.linear_to_srgb_u8(lin)).save(IMG/f'{iid}.jpg', quality=95)
    c = tmp/f'input/pb02_outputs/chunk{k//20:03d}'
    for sub in ['M2/binary_vessel/raw_binary', 'M2/optic_disc_cup/raw']: (c/sub).mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((280, 280), np.uint8)).save(c/'M2/binary_vessel/raw_binary'/f'{iid}.png'); Image.fromarray(np.zeros((280, 280), np.uint8)).save(c/'M2/optic_disc_cup/raw'/f'{iid}.png')
json.dump({'pca_components': [[-0.66, -0.75], [0.75, -0.66]], 'pca_mean': [32.2, 48.6], 'E_logT': [-0.73, -0.32, 0.68]}, open(PC1/'calibration.json', 'w'))
pd.DataFrame({'image_id': ids[:10], 'cond': 'P0', 'L': 50.0, 'a': 30.0, 'b': 40.0, 'lin_r': 0.3, 'lin_g': 0.1, 'lin_b': 0.035}).to_csv(PC1/'colour_stats.csv', index=False)
ns = globals()  # notebook cells run in __main__, so multiprocessing can pickle functions by name
exec(f"""import os, sys, json, time, glob, shutil, subprocess, pathlib
import numpy as np, pandas as pd
from PIL import Image
T_START=time.time(); WORK=pathlib.Path(r'{tmp}'); OUT=WORK/'pc07_outputs'; OUT.mkdir(exist_ok=True); IMAGES_DIR=r'{IMG}'
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
ana=pd.DataFrame({{'image_id': {ids!r}, 'patient_id': list(range({N})), 'camera': ['Canon CR']*{N}}})
labels=pd.DataFrame({{'image_id': {ids!r}, 'patient_age': [50.0]*{N}}})""", ns)
c3 = src[2].replace("'/kaggle/input/**/", f"'{tmp}/input/**/")
c3 = c3.replace("if not src.exists():", "if False:").replace("subprocess.run(['git','-C',str(src),'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)", "")
c3 = c3.replace("sys.path.insert(0, str(src/'M0_Preprocess'))", f"sys.path.insert(0, r'{AMDIR}')")
exec(c3, ns)
G = pd.read_csv(tmp/'pc07_outputs/g_colour.csv'); print('rows', len(G), '| L range', round(G.L.min(), 2), round(G.L.max(), 2), '| any error', 'error' in G and G['error'].notna().any())
