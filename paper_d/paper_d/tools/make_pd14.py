"""Builds notebooks/pd14_r5_seg_gpu.ipynb: AutoMorph on Fundus-AVSeg at three sizes and the same feature code on the manual tracing (protocol Section 9)."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
base = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd02_r1_gpu.ipynb'))['cells'] if c['cell_type'] == 'code']
C1 = r'''# Setup and image list
import os, sys, io, json, time, shutil, subprocess, pathlib, threading, queue, traceback
import numpy as np, pandas as pd, cv2
from PIL import Image
import h5py; assert hasattr(np, 'trapz'), 'AutoMorph needs numpy with trapz'
T_START = time.time(); BUDGET_S = 6.0*3600
WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pd14_outputs'; OUT.mkdir(exist_ok=True)
DATA = next(pathlib.Path(r) for r, d, _ in os.walk('/kaggle/input') if 'images' in d and 'annotation' in d and pathlib.Path(r).name == 'Fundus-AVSeg')
IDS = sorted(p.stem for p in (DATA/'images').glob('*.png')); CONDS = ['orig', 's880', 's521']; TARGET = {'s880': 880, 's521': 521}
assert len(IDS) == 100 and all((DATA/'annotation'/f'{i}.png').exists() for i in IDS); print('images', len(IDS), '| sizes', pd.Series(['%dx%d' % Image.open(DATA/'images'/f'{i}.png').size for i in IDS]).value_counts().to_dict(), flush=True)
'''
C3A = r'''# Crop diameter from AutoMorph's own crop code, and the copies
sys.path.insert(0, str(src/'M0_Preprocess')); import fundus_prep as prep
def encode(im): b = io.BytesIO(); im.save(b, 'JPEG', quality=95, subsampling=0); return b.getvalue()
def geometry(jpg):
    img = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    r, (cut, pad), _, _, rad, _, _ = prep.process_without_gb(img, img, [], [], []); return {'cut': [int(v) for v in cut], 'pad': [int(v) for v in pad], 'crop': 2*int(rad[0]), 'side': int(r.shape[0])}
CROP0 = {i: geometry(encode(Image.open(DATA/'images'/f'{i}.png').convert('RGB')))['crop'] for i in IDS}
SCALE = {(i, c): 1.0 if c == 'orig' else min(1.0, TARGET[c]/CROP0[i]) for i in IDS for c in CONDS}
print('crop diameter of the originals (px):', pd.Series(CROP0).describe()[['min', '50%', 'max']].to_dict(), '| scale 1 at s880:', sum(SCALE[i, 's880'] == 1 for i in IDS), flush=True)
def make_copy(iid, cond):
    im = Image.open(DATA/'images'/f'{iid}.png').convert('RGB'); s = SCALE[iid, cond]
    if s != 1.0: im = im.resize((round(s*im.width), round(s*im.height)), Image.LANCZOS)
    return encode(im)
'''
k = base[2].index("SKIP = (")
C3 = C3A + base[2][k:]
C4 = r'''# Segmentation in chunks of 50
ITEMS = [(i, c) for c in CONDS for i in IDS]; TASKS = [(ITEMS[j:j + 50], OUT/f'chunk{j//50:02d}') for j in range(0, len(ITEMS), 50)]
run_tasks(TASKS); S = pd.DataFrame(status); print('chunks', len(S), 'of', len(TASKS), '| inputs', int(S.n.sum()), '| hours', round((time.time() - T_START)/3600, 2))
'''
C5 = r'''# Manual tracing on AutoMorph's 912 grid
G = 912
def classes(iid):
    a = np.array(Image.open(DATA/'annotation'/f'{iid}.png').convert('RGB')) > 127; r, g, b = a[..., 0], a[..., 1], a[..., 2]
    L = np.zeros(r.shape, np.uint8); L[r & ~g & ~b] = 1; L[b & ~r & ~g] = 2; L[g & ~r & ~b] = 3; L[r & g & b] = 4; other = a.any(-1) & (L == 0); return L, other
def to_grid(L, geo, s):
    """nearest label at each grid point, through the crop that AutoMorph made of the copy with scale s"""
    u = np.floor((np.arange(G) + .5)*geo['side']/G).astype(int); c, p = geo['cut'], geo['pad']; out = np.zeros((G, G), np.uint8)
    y, x = u - p[0], u - p[2]; iy, ix = (y >= 0) & (y < p[1] - p[0]), (x >= 0) & (x < p[3] - p[2])
    h, w = L.shape; Y = np.minimum(np.floor((y[iy] + c[0] + .5)*h/c[4]).astype(int), h - 1); X = np.minimum(np.floor((x[ix] + c[2] + .5)*w/c[5]).astype(int), w - 1)
    out[np.ix_(iy, ix)] = L[np.ix_(Y, X)]; return out
GEO = {}; REF = {}; rows = []
for i in IDS:
    L, other = classes(i); n = {k: int((L == v).sum()) for k, v in (('artery', 1), ('vein', 2), ('crossing', 3), ('uncertain', 4))}; rows.append({'image': i, **n, 'other': int(other.sum())})
    for c in CONDS: GEO[i, c] = geometry(make_copy(i, c)); REF[i, c] = to_grid(L, GEO[i, c], SCALE[i, c])
P = pd.DataFrame(rows).set_index('image'); P['uncertain_pct'] = 100*P.uncertain/P[['artery', 'vein', 'crossing', 'uncertain']].sum(axis=1); P.to_csv(OUT/'annotation_pixels.csv')
print('annotated pixels, % of all vessel pixels:', (100*P[['artery', 'vein', 'crossing', 'uncertain', 'other']].sum()/P[['artery', 'vein', 'crossing', 'uncertain', 'other']].sum().sum()).round(3).to_dict()); print('uncertain share per image, %:', P.uncertain_pct.describe().round(3).to_dict())
'''
C6 = r'''# AutoMorph feature code, whole picture: the same steps for every segmentation and for the manual tracing
from skimage import io as skio
from skimage.morphology import remove_small_objects, skeletonize
FEAT = pathlib.Path('/tmp/feat'); shutil.rmtree(FEAT, ignore_errors=True); stem = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]
def masks(binary, av):
    """AutoMorph's cleaning: objects under 30 px removed, crossing pixels (green) count for both types"""
    f = lambda m: remove_small_objects(m, 30, connectivity=5); av = cv2.resize(av.astype(np.uint8), (G, G), interpolation=cv2.INTER_NEAREST) > 0
    return {'b': f(binary > 0), 'a': f(av[..., 0] | av[..., 1]), 'v': f(av[..., 2] | av[..., 1])}
SUB = {'b': 'binary_vessel/macular_centred_binary', 'a': 'artery_vein/macular_centred_artery', 'v': 'artery_vein/macular_centred_vein'}; UP = {'b': 'binary_vessel/binary_skeleton', 'a': 'artery_vein/artery_binary_skeleton', 'v': 'artery_vein/vein_binary_skeleton'}
def write(R, name, M):
    for k, m in M.items():
        for kind, x in (('process', m), ('skeleton', skeletonize(m))):
            d = R/'M2'/f'{SUB[k]}_{kind}'; d.mkdir(parents=True, exist_ok=True); skio.imsave(d/f'{name}.png', 255*x.astype('uint8'), check_contrast=False)
def dice(x, y): return 2*(x & y).sum()/max(x.sum() + y.sum(), 1)
info = pd.concat([pd.read_csv(OUT/f'chunk{j:02d}'/'M0/crop_info.csv') for j in range(len(TASKS))], ignore_index=True).drop_duplicates('Name'); info.index = info.Name.map(stem)
bad = [s for (i, c), g in GEO.items() for s in [f'{i}__{c}'] if s not in info.index or 2*info.radius[s] != g['crop']]; print('crops that differ from AutoMorph output:', len(bad))
NP = 4; parts = [FEAT/str(j)/'Results' for j in range(NP)]; D = []; same = {k: [0, 0] for k in SUB}; missing = []; n = 0
for part, folder in TASKS:
    for i, c in part:
        s = f'{i}__{c}'; pb, pa = folder/'M2/binary_vessel/resize_binary'/f'{s}.png', folder/'M2/artery_vein/resized'/f'{s}.png'
        if not (pb.exists() and pa.exists()): missing.append(s); continue
        M = masks(np.atleast_3d(skio.imread(pb))[..., 0], skio.imread(pa)[..., :3]); R = REF[i, c]; write(parts[n % NP], s, M); n += 1
        for k in SUB:
            q = folder/'M2'/UP[k]/f'{s}.png'
            if q.exists(): same[k][0] += int(np.array_equal(np.atleast_3d(skio.imread(q))[..., 0] > 0, skeletonize(M[k]))); same[k][1] += 1
        D.append({'image': i, 'cond': c, 'dice_artery': dice(M['a'], (R == 1) | (R == 3)), 'dice_vein': dice(M['v'], (R == 2) | (R == 3)), 'dice_vessel': dice(M['b'], R > 0)})
for i in IDS:
    R = REF[i, 'orig']; av = np.stack([R == 1, R == 3, R == 2], -1).astype(np.uint8)*255; write(parts[n % NP], f'{i}__manual', masks((R > 0).astype(np.uint8), av)); n += 1
man = info.loc[[f'{i}__orig' for i in IDS]].copy(); man['Name'] = [f'{i}__manual.png' for i in IDS]; allinfo = pd.concat([info, man], ignore_index=True)
pd.DataFrame(D).to_csv(OUT/'dice.csv', index=False); print('segmentations', len(D), '| missing', missing, '| skeleton equals AutoMorph output:', {k: f'{a} of {b}' for k, (a, b) in same.items()}, flush=True)
procs = []
for R in parts:
    (R/'M0').mkdir(parents=True, exist_ok=True); (R/'M3/Macular_centred/Width').mkdir(parents=True, exist_ok=True); allinfo.to_csv(R/'M0/crop_info.csv', index=False)
    pd.DataFrame({'Name': pd.Series(dtype=object)}).to_csv(R/'M3/Macular_centred/Disc_cup_results.csv', index=False)
    procs.append(subprocess.Popen([sys.executable, 'create_datasets_macular_centred.py'], cwd=src/'M3_feature_whole_pic/retipy', env=dict(os.environ, AUTOMORPH_DATA=str(R.parent)), stdout=open(R.parent/'log.txt', 'w'), stderr=subprocess.STDOUT))
print('return codes', [p.wait() for p in procs]); F = pd.concat([pd.read_csv(R/'M3/Macular_centred/Macular_Measurement.csv') for R in parts], ignore_index=True).replace(-1, np.nan)
F['image'], F['cond'] = F.Name.map(lambda x: stem(x).split('__')[0]), F.Name.map(lambda x: stem(x).split('__')[1]); allinfo.index = allinfo.Name.map(stem); F['scale_au'] = F.Name.map(stem).map(allinfo.Scale_resolution); F['crop'] = F.Name.map(stem).map(2*allinfo.radius)
for k, c in (('mean_width', 'Average_width'), ('arteriolar_width', 'Artery_Average_width'), ('venular_width', 'Vein_Average_width')): F[k] = F[c]/F.scale_au
F.rename(columns={'Vessel_density': 'vessel_density', 'Fractal_dimension': 'fractal_dimension'}).to_csv(OUT/'features.csv', index=False)
g = [pd.read_csv(OUT/f'chunk{j:02d}'/'M1/results_ensemble.csv')[['Name', 'Prediction']] for j in range(len(TASKS))]; pd.concat(g, ignore_index=True).to_csv(OUT/'quality.csv', index=False)
print('rows', len(F), '| non-missing by size:'); print(F.groupby('cond')[['Vessel_density', 'Fractal_dimension', 'arteriolar_width', 'venular_width']].count().to_string()); print('median crop:', F.groupby('cond').crop.median().to_dict(), '| hours', round((time.time() - T_START)/3600, 2))
'''
C7 = r'''# Clean-up
for _, am in WORKERS: shutil.rmtree(am, ignore_errors=True)
shutil.rmtree(src, ignore_errors=True); shutil.rmtree(FEAT, ignore_errors=True); print(sorted(p.name for p in OUT.iterdir()))
'''
if __name__ == '__main__':
    code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
    md = ['# pd14: Fundus-AVSeg, segmentation at three sizes and features (GPU T4 x2, internet on)\n', 'Input: the output of pd13-avseg-fetch-cpu. AutoMorph 9a953e5. Data: doi 10.6084/m9.figshare.27938034, CC BY 4.0.']
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md}] + [code(c) for c in (C1, base[1], C3, C4, C5, C6, C7)],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT/'notebooks'/'pd14_r5_seg_gpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
