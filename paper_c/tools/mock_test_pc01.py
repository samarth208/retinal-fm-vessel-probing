"""Mock test of PC01 cells 2, 4 (generation + colour stats), 6 (calibration) and 8 (checks) on synthetic fundus images.
AutoMorph is replaced by a fake that writes M0 images (= the input) and synthetic vessel/disc masks."""
import json, os, sys, time, pathlib, tempfile, shutil, threading
import numpy as np, pandas as pd
from PIL import Image
ROOT = pathlib.Path(sys.argv[1]); nb = json.load(open(ROOT/'notebooks/pc01_pilot_gpu.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); IMG = tmp/'fundus_photos'; IMG.mkdir()
rng = np.random.default_rng(0); N = 300; S = 320
yy, xx = np.mgrid[:S, :S]; r = np.hypot(yy-S/2, xx-S/2); fov = r < S*0.46
VES = np.zeros((S, S), bool)
for k in range(6):
    ang = k*np.pi/6; d = np.abs((xx-S/2)*np.sin(ang)-(yy-S/2)*np.cos(ang)); VES |= (d < 2+k % 3) & fov
DISC = np.hypot(yy-S/2, xx-S*0.75) < 18
ids = [f'img{i:05d}' for i in range(N)]; cams = ['Canon CR' if i % 3 else 'NIKON NF5050' for i in range(N)]
pig = rng.normal(0, 1, N); ages = rng.integers(20, 90, N)
import importlib.util
spec = importlib.util.spec_from_file_location('R', ROOT/'tools/recolor.py'); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
for i, iid in enumerate(ids):
    base = np.array([0.30, 0.10, 0.035]) * np.exp(-0.25*pig[i]*np.array([0.5, 0.72, 1.3])) * np.exp(-0.002*(ages[i]-50)*np.array([0.02, 0.08, 0.22])*5)
    lin = np.zeros((S, S, 3)) + base*(1-0.3*(r/S))[..., None]; lin[VES] *= [0.55, 0.35, 0.45]; lin[DISC] = [0.8, 0.6, 0.4]
    lin = lin + rng.standard_normal(lin.shape)*np.sqrt(2e-3*lin + 1e-6); lin[~fov] = 0
    Image.fromarray(R.linear_to_srgb_u8(lin)).save(IMG/f'{iid}.jpg', quality=95)
ns = {}
# minimal stand-in for cell 1
pre = f"""
import os, sys, json, time, glob, shutil, subprocess, pathlib, threading, queue, traceback, io
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600
WORK = pathlib.Path(r'{tmp}'); OUT = WORK/'pc01_outputs'; OUT.mkdir(exist_ok=True)
IMAGES_DIR = r'{IMG}'
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
B = pd.DataFrame({{'image_id': {ids!r}, 'camera': {cams!r}}}); PILOT = B.iloc[:50].reset_index(drop=True)
AGE = pd.Series({[float(a) for a in ages]!r})
"""
exec(pre, ns)
exec(src[1].replace("open('/kaggle/working/recolor.py','w')", f"open(r'{tmp}/recolor.py','w')").replace("sys.path.insert(0, '/kaggle/working')", f"sys.path.insert(0, r'{tmp}')"), ns)
exec(src[3], ns)   # cell 4: functions
# fake AutoMorph-backed run_tasks: same row logic as the real worker, with synthetic outputs
def fake_run_tasks(tasks, stage, p0_dir_of=None):
    for items, cdir in tasks:
        t0 = time.time(); res = tmp/'Results'; shutil.rmtree(res, ignore_errors=True); (res/'M0/images').mkdir(parents=True)
        cdir.mkdir(parents=True, exist_ok=True)
        for sub in ['M2/binary_vessel/raw_binary', 'M2/optic_disc_cup/raw', 'M2/binary_vessel/macular_centred_binary_skeleton', 'M2/artery_vein/macular_centred_artery_process', 'M1']:
            (cdir/sub).mkdir(parents=True, exist_ok=True)
        names = []
        for iid, cond, seed in items:
            by, cf = ns['make_bytes'](iid, cond, seed); s = f'{iid}__{cond}'; names.append(s)
            import io as _io; Image.open(_io.BytesIO(by)).save(res/'M0/images'/(s+'.png'))
            Image.fromarray((VES*255).astype(np.uint8)).save(cdir/'M2/binary_vessel/raw_binary'/(s+'.png'))
            Image.fromarray((DISC*255).astype(np.uint8)).save(cdir/'M2/optic_disc_cup/raw'/(s+'.png'))
            for sub in ['M2/binary_vessel/macular_centred_binary_skeleton', 'M2/artery_vein/macular_centred_artery_process']: (cdir/sub/(s+'.png')).write_bytes(b'x')
            row = {'image_id': iid, 'cond': cond, 'clip_frac': cf, 'chunk': cdir.name}
            mdir = p0_dir_of[iid] if p0_dir_of else cdir; mstem = f'{iid}__P0'
            row.update(ns['colour_stats'](res/'M0/images'/(s+'.png'), mdir/'M2/binary_vessel/raw_binary'/(mstem+'.png'), mdir/'M2/optic_disc_cup/raw'/(mstem+'.png')))
            ns['STAT_ROWS'].append(row)
        pd.DataFrame({'Name': [f'../Results/M0/images/{n}.png' for n in names], 'Prediction': 0}).to_csv(cdir/'M1/results_ensemble.csv', index=False)
        ns['status'].append({'stage': stage, 'chunk': cdir.name, 'gpu': 0, 'n_inputs': len(items), 'rc': 0, 'sec': round(time.time()-t0, 1), 'n_skel': len(items), 'n_av_proc': len(items), 'error': ''})
ns['run_tasks'] = fake_run_tasks
for k in (4, 5, 6, 7):      # cells 5 (stage 1), 6 (calibration), 7 (stage 2), 8 (checks)
    t = time.time(); exec(src[k], ns); print(f'--- mock cell {k+1} ok ({time.time()-t:.1f} s)')
C = ns['CAL']
print('d0', {k: round(v, 4) for k, v in C['d0'].items()}, '| s_lens', round(C['s_lens'], 3), '| a', np.round(C['a'], 6), '| b', np.round(C['b'], 8))
print('cos E vs melanin chroma', round(C['cos_E_melanin_chroma'], 3), '| E logT', np.round(C['E_logT'], 3))
