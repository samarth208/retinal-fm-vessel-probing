"""Mock test of pd02: synthetic images, AutoMorph replaced by a stub run.sh that crops, grades and writes masks."""
import io, json, pathlib, shutil, tempfile
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/'pd02_r1_gpu.ipynb'))['cells'] if c['cell_type'] == 'code']
M = pathlib.Path(tempfile.mkdtemp()); (M/'in/b/fundus_photos').mkdir(parents=True); fz = M/'in/k/pd01_outputs'; fz.mkdir(parents=True); (M/'work').mkdir()
im = Image.new('RGB', (597, 461)); ImageDraw.Draw(im).ellipse([10, -60, 587, 517], fill=(150, 70, 30)); b = io.BytesIO(); im.save(b, 'JPEG', quality=95)
ids = [f'img{i:05d}' for i in range(300)]
for i in ids: (M/'in/b/fundus_photos'/f'{i}.jpg').write_bytes(b.getvalue())
pd.DataFrame({'image_id': ids, 'patient_id': range(300)}).to_csv(fz/'r1_sample.csv', index=False); json.dump({'S880': .304, 'S18': .18}, open(fz/'freeze.json', 'w'))
STUB = """import os, csv, shutil
from PIL import Image
shutil.rmtree('Results', ignore_errors=True)
P = ['M2/binary_vessel/macular_centred_binary_skeleton','M2/artery_vein/macular_centred_artery_process','M2/artery_vein/macular_centred_vein_process','M2/optic_disc_cup/raw','M2/binary_vessel/raw']
for p in P + ['M0','M1']: os.makedirs('Results/'+p)
c = csv.writer(open('Results/M0/crop_info.csv','w')); q = csv.writer(open('Results/M1/results_ensemble.csv','w')); c.writerow(['Name','radius']); q.writerow(['Name','Prediction'])
for f in sorted(os.listdir('images')):
    im = Image.open('images/'+f); n = f[:-4]+'.png'; c.writerow([n, im.width/2]); q.writerow([n, 2 if '__s18' in f and int(f[3:8]) % 10 == 0 else 0])
    for p in P: Image.new('L', (4, 4)).save('Results/'+p+'/'+n)
"""
for g in (0, 1):
    d = M/f'work/AM_gpu{g}'; d.mkdir(); (d/'stub.py').write_text(STUB); (d/'run.sh').write_text('python3 stub.py\n'); (d/'generate_resolution.py').write_text('')
ns = {}
for k, c in enumerate(cells):
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}/in'").replace("'/kaggle/working'", f"'{M}/work'").replace('STAGGER = 20', 'STAGGER = 0')
    if k == 1: ns['WORKERS'] = [(g, M/f'work/AM_gpu{g}') for g in (0, 1)]; ns['src'] = M/'work/none'; continue
    exec(c, ns)
Q = ns['Q']; w = Q.groupby('cond').crop.median()
assert len(Q) == 1500 and Q[['vessel', 'artery', 'vein', 'disc']].all().all()
assert w['c100'] == 597 and w['s50'] == round(.5*597) and w['s880'] == round(.304*597) and w['s18'] == round(.18*597)
assert (Q[Q.cond == 's18'].grade == 2).sum() == 30 and not (M/'work/pd02_outputs/chunk00/M2/binary_vessel/raw').exists()
j = Image.open(io.BytesIO(ns['make_copy'](ids[0], 's18'))); assert j.size == (round(.18*597), round(.18*461)) and j.layer[0][1:3] == (1, 1)
print('MOCK TEST PASSED'); shutil.rmtree(M, ignore_errors=True)
