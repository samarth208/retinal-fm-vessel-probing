"""Builds the AutoMorph segmentation notebooks that share one runner:
pd03_heldout_orig_gpu (held-out originals), pd04_heldout_common_gpu (held-out images at the common resolution) and pd05_r6_copies_gpu (remaining R6 copies)."""
import json, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parents[1]
base = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd02_r1_gpu.ipynb'))['cells'] if c['cell_type'] == 'code']
NAMES = {'orig': ('pd03_heldout_orig_gpu', 'held-out originals, files unaltered'), 'common': ('pd04_heldout_common_gpu', 'held-out images reduced to the common resolution'), 'r6': ('pd05_r6_copies_gpu', 'S880 and S18 copies for R6')}
C1 = r'''# Setup and job list
JOB = '@JOB@'; START = 0
import os, sys, io, json, time, shutil, subprocess, pathlib, threading, queue, traceback
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600
INP = '/kaggle/input'; WORK = pathlib.Path('/kaggle/working'); OUT = WORK/f'seg_{JOB}'; OUT.mkdir(exist_ok=True)
def find(name):
    for root, dirs, _ in os.walk(INP):
        if name in dirs: return os.path.join(root, name)
        dirs[:] = [d for d in dirs if d != 'fundus_photos' and not d.startswith('chunk')]
    raise FileNotFoundError(name)
IMAGES_DIR = find('fundus_photos'); FRZ = pathlib.Path(find('pd01_outputs'))
frz = json.load(open(FRZ/'freeze.json')); held = pd.read_csv(FRZ/'heldout.csv'); r6 = pd.read_csv(FRZ/'r6_set.csv')
CROP = {g['grp']: g['crop'] for g in frz['groups']}
if JOB == 'orig': ITEMS = [(i, 'orig', None) for i in held.image_id]
elif JOB == 'common': ITEMS = [(i, 'common', min(1.0, 880/CROP[g])) for i, g in zip(held.image_id, held.grp)]
else: ITEMS = [(i, 's18', frz['S18']) for i in r6[r6.set == 'heldout'].image_id] + [(i, c, frz[c.upper()]) for i in r6[r6.set == 'paper1'].image_id for c in ('s880', 's18')]
SCALE = {(i, c): s for i, c, s in ITEMS}; assert len(SCALE) == len(ITEMS)
print(JOB, '| inputs', len(ITEMS), '| images', len({i for i, _, _ in ITEMS}), '| scales', pd.Series([str(None if s is None else round(s, 5)) for _, _, s in ITEMS]).value_counts().to_dict(), flush=True)
'''
old = base[2][base[2].index('def make_copy'):base[2].index("SKIP = (")]
new = r'''def make_copy(iid, cond):
    p = os.path.join(IMAGES_DIR, iid + '.jpg'); s = SCALE[iid, cond]
    if s is None: return open(p, 'rb').read()
    im = Image.open(p).convert('RGB')
    if s != 1.0: im = im.resize((round(s*im.width), round(s*im.height)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=95, subsampling=0); return b.getvalue()
'''
C3 = base[2].replace(old, new)
C4 = r'''# Run in chunks of 100 inputs
TASKS = [([(i, c) for i, c, _ in ITEMS[k:k + 100]], OUT/f'chunk{k//100:02d}') for k in range(0, len(ITEMS), 100)]
run_tasks(TASKS[START:])
S = pd.DataFrame(status); n_in = int(S.n.sum()); left = [t[1].name for t in TASKS[START:] if t[1].name not in set(S.chunk)]
print('\nchunks', len(S), 'of', len(TASKS) - START, '| not run', left, '| inputs', n_in, '| GPU s per input per GPU', round(S.sec.sum()/n_in, 2), '| session s per input', round((time.time() - T_START)/n_in, 2))
'''
i = base[4].index("Q = pd.DataFrame(rows)")
C5 = base[4][:i] + r'''Q = pd.DataFrame(rows); print(Q.groupby('cond')[['vessel', 'artery', 'vein', 'disc']].agg(['mean', 'sum']).round(3).to_string())
print('\nmedian crop diameter (px):', Q.groupby('cond').crop.median().round(1).to_dict()); print('\nquality grade (2 = reject):'); print(pd.crosstab(Q.cond, Q.grade).to_string())
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(True)}
for job, (name, title) in NAMES.items():
    md = [f'# {name[:4]}: {title} (GPU T4 x2, internet on)\n', 'Inputs: BRSET and the output of pd01-freeze-cpu. AutoMorph 9a953e5, segmentation only.']
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md}] + [code(c) for c in (C1.replace('@JOB@', job), base[1], C3, C4, C5, base[5])],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT/'notebooks'/f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
