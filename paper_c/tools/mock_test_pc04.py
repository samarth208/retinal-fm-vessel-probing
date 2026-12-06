"""Mock test of PC04 (shard 0) cells 2, 4, 5, 6, 7 on synthetic fundus images; AutoMorph replaced by a stub (as in mock_test_pc01).
Fake PC01 output: b_sample.csv, calibration.json (real PC01 values), colour_stats.csv (P0 rows), s1_chunk00/01 P0 masks."""
import json, os, sys, time, pathlib, tempfile, shutil, io
import numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(sys.argv[1]); nb = json.load(open(ROOT/'notebooks/pc04_fullB_shard0_gpu.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); IMG = tmp/'fundus_photos'; IMG.mkdir(); PC1 = tmp/'pc01_outputs'; PC1.mkdir()
rng = np.random.default_rng(0); N = 300; S = 256
yy, xx = np.mgrid[:S, :S]; r = np.hypot(yy-S/2, xx-S/2); fov = r < S*0.46
VES = np.zeros((S, S), bool)
for k in range(6):
    ang = k*np.pi/6; d = np.abs((xx-S/2)*np.sin(ang)-(yy-S/2)*np.cos(ang)); VES |= (d < 2+k % 3) & fov
DISC = np.hypot(yy-S/2, xx-S*0.75) < 16
import importlib.util
spec = importlib.util.spec_from_file_location('R', ROOT/'tools/recolor.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
ids = [f'img{i:05d}' for i in range(N)]; pig = rng.normal(0, 1, N)
for i, iid in enumerate(ids):
    base = np.array([0.30, 0.10, 0.035]) * np.exp(np.array([-0.30, -0.13, 0.27])*pig[i]*0.5)
    lin = np.zeros((S, S, 3)) + base*(1-0.3*(r/S))[..., None]; lin[VES] *= [0.55, 0.35, 0.45]; lin[DISC] = [0.8, 0.6, 0.4]
    lin = lin + rng.standard_normal(lin.shape)*np.sqrt(2e-4*lin + 1e-6); lin[~fov] = 0
    Image.fromarray(R.linear_to_srgb_u8(lin)).save(IMG/f'{iid}.jpg', quality=95)
pd.DataFrame({'image_id': ids, 'patient_id': [i//2 for i in range(N)], 'camera': ['Canon CR' if i % 3 else 'NIKON NF5050' for i in range(N)]}).to_csv(PC1/'b_sample.csv', index=False)
CAL0 = {"pca_components": [[-0.6600566348821686, -0.7512158403202289], [0.7512158403202289, -0.6600566348821686]], "pca_mean": [32.24983157912011, 48.567612385113186],
        "pig_sign": 1.0, "rps_sd": 12.176006642057342, "E_logT": [-0.7323834496950229, -0.31864957574824443, 0.675684266977731], "E_rps_target": 26.486825393883215,
        "a": [2e-06, 3.2e-06, 3.1e-06], "b": [1.4e-06, 1e-07, 0.0], "T": {"LY": [0.9280288680828163, 0.7379003733101563, 0.4482567667778674]},
        "L_by_rps_tertile": {"0": 56.13, "1": 50.14, "2": 44.03}}
json.dump(CAL0, open(PC1/'calibration.json', 'w'))
for c in range(2):
    for sub in ['M2/binary_vessel/raw_binary', 'M2/optic_disc_cup/raw']: (PC1/f's1_chunk{c:02d}'/sub).mkdir(parents=True)
ns = {}
pre = f"""
import os, sys, json, time, glob, shutil, subprocess, pathlib, threading, queue, traceback, io
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600; SHARD = 0
WORK = pathlib.Path(r'{tmp}'); OUT = WORK/'pc04_outputs'; OUT.mkdir(exist_ok=True)
IMAGES_DIR = r'{IMG}'; PC1 = pathlib.Path(r'{PC1}')
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
B = pd.read_csv(PC1/'b_sample.csv'); CAL0 = json.load(open(PC1/'calibration.json'))
IDS = list(B.image_id[SHARD*150:(SHARD+1)*150])
P0DIR = {{iid: PC1/f's1_chunk{{i//150:02d}}' for i, iid in enumerate(B.image_id)}}
"""
exec(pre, ns)
exec(src[1].replace("open('/kaggle/working/recolor.py','w')", f"open(r'{tmp}/recolor.py','w')").replace("sys.path.insert(0, '/kaggle/working')", f"sys.path.insert(0, r'{tmp}')"), ns)
exec(src[3], ns)
rows = []
for i, iid in enumerate(ids):
    d = PC1/f's1_chunk{i//150:02d}'
    Image.fromarray((VES*255).astype(np.uint8)).save(d/'M2/binary_vessel/raw_binary'/f'{iid}__P0.png'); Image.fromarray((DISC*255).astype(np.uint8)).save(d/'M2/optic_disc_cup/raw'/f'{iid}__P0.png')
    by, cf = ns['make_bytes'](iid, 'P0', 11+i); p = tmp/'p0.png'; Image.open(io.BytesIO(by)).save(p)
    rows.append({'image_id': iid, 'cond': 'P0', 'clip_frac': cf, **ns['colour_stats'](p, d/'M2/binary_vessel/raw_binary'/f'{iid}__P0.png', d/'M2/optic_disc_cup/raw'/f'{iid}__P0.png')})
pd.DataFrame(rows).to_csv(PC1/'colour_stats.csv', index=False)
exec(src[4], ns); print('--- cell 5 ok')
def fake_run_tasks(tasks, stage, p0_dir_of=None):
    for items, cdir in tasks:
        t0 = time.time(); res = tmp/'Results'; shutil.rmtree(res, ignore_errors=True); (res/'M0/images').mkdir(parents=True); (cdir/'M1').mkdir(parents=True, exist_ok=True)
        names = []
        for iid, cond, seed in items:
            by, cf = ns['make_bytes'](iid, cond, seed); s = f'{iid}__{cond}'; names.append(s); Image.open(io.BytesIO(by)).save(res/'M0/images'/(s+'.png'))
            mdir = p0_dir_of[iid]; row = {'image_id': iid, 'cond': cond, 'clip_frac': cf, 'chunk': cdir.name}
            row.update(ns['colour_stats'](res/'M0/images'/(s+'.png'), mdir/'M2/binary_vessel/raw_binary'/f'{iid}__P0.png', mdir/'M2/optic_disc_cup/raw'/f'{iid}__P0.png')); ns['STAT_ROWS'].append(row)
        pd.DataFrame({'Name': [f'../Results/M0/images/{n}.png' for n in names], 'Prediction': 0}).to_csv(cdir/'M1/results_ensemble.csv', index=False)
        ns['status'].append({'stage': stage, 'chunk': cdir.name, 'gpu': 0, 'n_inputs': len(items), 'rc': 0, 'sec': round(time.time()-t0, 1), 'n_skel': len(items), 'n_av_proc': len(items), 'error': ''})
ns['run_tasks'] = fake_run_tasks
t = time.time(); exec(src[5], ns); print(f'--- cell 6 ok ({time.time()-t:.0f} s)')
exec(src[6], ns); print('--- cell 7 ok')
