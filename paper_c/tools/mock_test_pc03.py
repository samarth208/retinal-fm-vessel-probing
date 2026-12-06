"""Mock test of PC03 cell 4 metrics(): synthetic FIVES-like image + manual mask, AutoMorph replaced by
'M0 = fundus_prep crop of the image' and 'raw_binary = aligned manual mask with 10% of vessel pixels removed'.
Expected: shape_match 1, sens ~0.9, spec ~1, dice ~0.95, vd_am < vd_man, fd similar."""
import json, sys, pathlib, tempfile, types
import numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(sys.argv[1]); AM = pathlib.Path(sys.argv[2])   # AM: folder containing fundus_prep.py
nb = json.load(open(ROOT/'notebooks/pc03_fives_gpu.ipynb')); src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); rng = np.random.default_rng(0)
H, W = 600, 700; yy, xx = np.mgrid[:H, :W]; fov = np.hypot(yy-H/2, xx-W/2) < 270
img = np.zeros((H, W, 3), np.uint8); img[fov] = [180, 90, 40]
man = np.zeros((H, W), bool)
for k in range(8):
    ang = k*np.pi/8; d = np.abs((xx-W/2)*np.sin(ang)-(yy-H/2)*np.cos(ang)); man |= (d < 2+k % 3) & fov
img[man] = [120, 40, 25]; disc = (np.hypot(yy-H/2, xx-W*0.7) < 25) & fov; img[disc] = [240, 200, 150]
(tmp/'orig').mkdir(); (tmp/'gt').mkdir(); Image.fromarray(img).save(tmp/'orig/100_D.png'); Image.fromarray((man*255).astype(np.uint8)).save(tmp/'gt/100_D.png')
ns = {}
exec("import numpy as np, pandas as pd, pathlib, sys\nfrom PIL import Image", ns)
spec = __import__('importlib.util').util.spec_from_file_location('R', ROOT/'tools/recolor.py'); R = __import__('importlib.util').util.module_from_spec(spec); spec.loader.exec_module(R); ns['R'] = R
ns['WORKERS'] = [(0, AM.parent)]
cell4 = src[3].replace("sys.path.insert(0, str(WORKERS[0][1]/'M0_Preprocess'))", f"sys.path.insert(0, r'{AM}')")
cell4 = cell4.split("SKIP = [")[0]   # functions only
exec(cell4, ns)
FP = ns['FP']; r_img, borders, fovm, lab, *_ = FP.process_without_gb(img.copy(), (man*255).astype(np.uint8), [], [], [])
Rr = tmp/'Results'; (Rr/'M0/images').mkdir(parents=True); (Rr/'M2/binary_vessel/raw_binary').mkdir(parents=True); (Rr/'M2/optic_disc_cup/raw').mkdir(parents=True)
Image.fromarray(r_img).save(Rr/'M0/images/te_100_D.png')
am = lab > 127; drop = am & (rng.random(am.shape) < 0.10); am = am & ~drop
Image.fromarray((am*255).astype(np.uint8)).save(Rr/'M2/binary_vessel/raw_binary/te_100_D.png')
_, _, _, dl, *_ = FP.process_without_gb(img.copy(), (disc*255).astype(np.uint8), [], [], [])
Image.fromarray(dl).save(Rr/'M2/optic_disc_cup/raw/te_100_D.png')
row = types.SimpleNamespace(file='100_D.png', uid='te_100_D', path=str(tmp/'orig/100_D.png'), gt_path=str(tmp/'gt/100_D.png'), split='test', category='D')
m = ns['metrics'](row, Rr)
print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
print('box_fd full square', round(ns['box_fd'](np.ones((256, 256), bool)), 3), '| line', round(ns['box_fd'](np.eye(256, dtype=bool)), 3))
