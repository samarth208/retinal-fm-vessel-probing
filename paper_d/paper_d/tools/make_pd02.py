"""Builds notebooks/pd02_r1_gpu.ipynb: experiment R1, 300 images at five sizes, AutoMorph M0 to M2 on two T4 GPUs."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C1 = r'''# Setup
import os, sys, io, json, time, shutil, subprocess, pathlib, threading, queue, traceback
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600
INP = '/kaggle/input'; WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pd02_outputs'; OUT.mkdir(exist_ok=True)
def find(name):
    for root, dirs, _ in os.walk(INP):
        if name in dirs: return os.path.join(root, name)
        dirs[:] = [d for d in dirs if d != 'fundus_photos' and not d.startswith('chunk')]
    raise FileNotFoundError(name)
IMAGES_DIR = find('fundus_photos'); FRZ = pathlib.Path(find('pd01_outputs'))
frz = json.load(open(FRZ/'freeze.json')); R1 = pd.read_csv(FRZ/'r1_sample.csv'); assert len(R1) == 300
SCALE = {'c100': 1.0, 's50': 0.50, 's880': frz['S880'], 's25': 0.25, 's18': frz['S18']}
print('images', len(R1), R1.patient_id.nunique(), 'patients | scales', {k: round(v, 5) for k, v in SCALE.items()}, '| Pillow', Image.__version__, flush=True)
'''
C2 = r'''# AutoMorph at the fixed commit, one working copy per GPU
COMMIT = '9a953e5edfa419b454e9fb7b06235eb413828d05'; src = WORK/'AutoMorph_src'
if not src.exists():
    r = subprocess.run(['git', 'clone', 'https://github.com/rmaphoh/AutoMorph.git', str(src)], capture_output=True, text=True); print('clone', r.returncode, r.stderr[-200:])
subprocess.run(['git', '-C', str(src), 'checkout', '-q', COMMIT], check=True)
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'efficientnet_pytorch==0.7.1', '--no-deps'])
head = subprocess.run(['git', '-C', str(src), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(); assert head == COMMIT, head
OLD = "        shutil.copy(name_list[i], f'{AUTOMORPH_DATA}/Results/M1/Bad_quality/')\n"
NEW = OLD + "        shutil.copy(name_list[i], f'{AUTOMORPH_DATA}/Results/M1/Good_quality/')  # segment every input; the grade stays in results_ensemble.csv\n"
WORKERS = []
for g in (0, 1):
    d = WORK/f'AM_gpu{g}'
    if not d.exists(): subprocess.run(['cp', '-a', str(src), str(d)], check=True)
    for sh in ('M1_Retinal_Image_quality_EyePACS/test_outside.sh', 'M2_Vessel_seg/test_outside.sh', 'M2_Artery_vein/test_outside.sh'):
        subprocess.run(['sed', '-i', '-E', 's/CUDA_VISIBLE_DEVICES=[^ ]+ //', str(d/sh)], check=True)
    q = d/'M1_Retinal_Image_quality_EyePACS/merge_quality_assessment.py'; t = q.read_text(); assert t.count(OLD) == 1
    q.write_text(t.replace(OLD, NEW)); WORKERS.append((g, d))
import torch; print('AutoMorph', head[:7], '| GPUs', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)
'''
C3 = r'''# Image copies and chunk runner
def make_copy(iid, cond):
    im = Image.open(os.path.join(IMAGES_DIR, iid + '.jpg')).convert('RGB'); s = SCALE[cond]
    if s != 1.0: im = im.resize((round(s*im.width), round(s*im.height)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=95, subsampling=0); return b.getvalue()
SKIP = ('uncertainty', 'binary_vessel/raw/', 'binary_vessel/resize/')
def save_chunk(am, cdir):
    res = am/'Results'
    for p in [res/'M0/crop_info.csv', *res.glob('M1/*.csv')]:
        if p.exists(): q = cdir/p.relative_to(res); q.parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, q)
    for d in sorted(res.glob('M2/*/*')):
        rel = str(d.relative_to(res)) + '/'
        if d.is_dir() and not any(s in rel for s in SKIP): shutil.copytree(d, cdir/rel, dirs_exist_ok=True)
count = lambda p: len(os.listdir(p)) if p.is_dir() else 0
status = []; lock = threading.Lock()
def run_chunk(am, gpu, items, cdir):
    img = am/'images'; shutil.rmtree(img, ignore_errors=True); img.mkdir()
    for iid, cond in items: (img/f'{iid}__{cond}.jpg').write_bytes(make_copy(iid, cond))
    subprocess.run([sys.executable, 'generate_resolution.py'], cwd=am, capture_output=True, check=True)
    with open(cdir.parent/f'{cdir.name}.log', 'w') as f:
        rc = subprocess.run(['bash', 'run.sh', '--no_feature'], cwd=am, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))).returncode
    cdir.mkdir(parents=True, exist_ok=True); save_chunk(am, cdir)
    crops = pd.read_csv(cdir/'M0/crop_info.csv'); m2 = cdir/'M2'
    return {'rc': rc, 'cropped': len(crops), 'graded': len(pd.read_csv(cdir/'M1/results_ensemble.csv')), 'skeleton': count(m2/'binary_vessel/macular_centred_binary_skeleton'),
            'artery': count(m2/'artery_vein/macular_centred_artery_process'), 'disc': count(m2/'optic_disc_cup/raw')}
def run_tasks(tasks):
    q = queue.Queue(); [q.put(t) for t in tasks]
    def worker(gpu, am):
        while True:
            try: items, cdir = q.get_nowait()
            except queue.Empty: return
            rate = np.mean([s['sec']/s['n'] for s in status]) if status else 19.0
            if time.time() - T_START + 1.3*rate*len(items) > BUDGET_S: print('time budget reached,', cdir.name, 'not started', flush=True); return
            t0 = time.time(); row = {'chunk': cdir.name, 'gpu': gpu, 'n': len(items)}
            try: row.update(run_chunk(am, gpu, items, cdir))
            except Exception: row['error'] = traceback.format_exc()[-500:]
            row['sec'] = round(time.time() - t0, 1)
            with lock: status.append(row); pd.DataFrame(status).to_csv(OUT/'status.csv', index=False); print(row, f'| {(time.time() - T_START)/3600:.2f} h', flush=True)
    ts = [threading.Thread(target=worker, args=w) for w in WORKERS]
    for t in ts: t.start(); time.sleep(STAGGER)
    for t in ts: t.join()
STAGGER = 20
'''
C4 = r'''# Run: 15 chunks of 20 images x 5 sizes; the first chunk is the technical check
CONDS = list(SCALE); ids = list(R1.image_id)
TASKS = [([(i, c) for i in ids[k:k + 20] for c in CONDS], OUT/f'chunk{k//20:02d}') for k in range(0, len(ids), 20)]
run_tasks(TASKS)
S = pd.DataFrame(status); n_in = int(S.n.sum())
print('\nchunks', len(S), 'of', len(TASKS), '| inputs', n_in, '| GPU s per input per GPU', round(S.sec.sum()/n_in, 2), '| session s per input', round((time.time() - T_START)/n_in, 2))
'''
C5 = r'''# Completeness and quality grades by size (no measurement is read here)
stem = lambda n: os.path.basename(str(n)).rsplit('.', 1)[0]; cond = lambda n: stem(n).split('__')[1]
rows = []
for d in sorted(OUT.glob('chunk[0-9][0-9]')):
    have = {k: {stem(f) for f in os.listdir(d/p)} if (d/p).is_dir() else set() for k, p in (('vessel', 'M2/binary_vessel/macular_centred_binary_skeleton'), ('artery', 'M2/artery_vein/macular_centred_artery_process'), ('vein', 'M2/artery_vein/macular_centred_vein_process'), ('disc', 'M2/optic_disc_cup/raw'))}
    grade = {stem(n): p for n, p in pd.read_csv(d/'M1/results_ensemble.csv')[['Name', 'Prediction']].values}
    crop = {stem(n): 2*r for n, r in pd.read_csv(d/'M0/crop_info.csv')[['Name', 'radius']].values}
    for i, c in next(t for t in TASKS if t[1].name == d.name)[0]:
        s = f'{i}__{c}'; rows.append({'chunk': d.name, 'cond': c, 'crop': crop.get(s, np.nan), 'grade': grade.get(s, np.nan), **{k: s in v for k, v in have.items()}})
Q = pd.DataFrame(rows); print(Q.groupby('cond')[['vessel', 'artery', 'vein', 'disc']].mean().round(3).reindex(CONDS).to_string())
print('\nmedian crop diameter (px):', Q.groupby('cond').crop.median().reindex(CONDS).round(1).to_dict()); print('\nquality grade (2 = reject):'); print(pd.crosstab(Q.cond, Q.grade).reindex(CONDS).to_string())
f = Q[(Q.chunk == 'chunk00') & (Q.cond == 's880')]; print('\ntechnical check, first 20 images at S880:', round(float((f.vessel & f.artery & f.vein).mean()), 3), 'complete (needs 0.80)')
'''
C6 = r'''# Clean-up
for _, am in WORKERS: shutil.rmtree(am, ignore_errors=True)
shutil.rmtree(src, ignore_errors=True)
size = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(OUT) for f in fs)
print('output GB', round(size/1e9, 2), '| session h', round((time.time() - T_START)/3600, 2))
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd02: R1, controlled downsampling (GPU T4 x2, internet on)\n', 'Inputs: BRSET and the output of pd01-freeze-cpu. 300 images at 100%, 50%, S880, 25% and S18, segmented by AutoMorph 9a953e5.']}] + [code(c) for c in (C1, C2, C3, C4, C5, C6)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT/'notebooks'/'pd02_r1_gpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
