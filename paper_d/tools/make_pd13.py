"""Builds notebooks/pd13_avseg_fetch_cpu.ipynb: downloads Fundus-AVSeg from Figshare and checks files, sizes and label colours."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
C = r'''# Download, checksum, contents
import hashlib, os, pathlib, urllib.request, zipfile
import numpy as np, pandas as pd
from PIL import Image
URL, MD5 = 'https://ndownloader.figshare.com/files/54093641', '20c85c9343ff95435f131b684afadd50'
Z, OUT = pathlib.Path('/tmp/avseg.zip'), pathlib.Path('/kaggle/working/avseg'); urllib.request.urlretrieve(URL, Z)
got = hashlib.md5(Z.read_bytes()).hexdigest(); print('bytes', Z.stat().st_size, '| md5 correct', got == MD5); assert got == MD5
zipfile.ZipFile(Z).extractall(OUT); files = [p for p in OUT.rglob('*') if p.is_file() and '__MACOSX' not in str(p)]
print(pd.Series([str(p.relative_to(OUT).parent) + ' ' + p.suffix for p in files]).value_counts().to_string())
img = {p.name: p for p in files if p.parent.name == 'images' and p.suffix == '.png'}; ann = {p.name: p for p in files if p.parent.name == 'annotation' and p.suffix == '.png'}
print('images', len(img), '| annotations', len(ann), '| same names', set(img) == set(ann)); rows, colours = [], {}
for n in sorted(img):
    a, b = Image.open(img[n]), Image.open(ann[n]); m = np.array(b.convert('RGB')); c, k = np.unique(m.reshape(-1, 3), axis=0, return_counts=True)
    for x, y in zip(map(tuple, c.tolist()), k): colours[x] = colours.get(x, 0) + int(y)
    rows.append({'image size': '%dx%d' % a.size, 'same size as label': a.size == b.size, 'label mode': b.mode, 'type': n.rsplit('.', 1)[0].split('_')[-1]})
T = pd.DataFrame(rows); print(T.groupby(['image size', 'same size as label', 'label mode']).size().to_string()); print(T.type.value_counts().to_dict())
s = pd.Series(colours).sort_values(ascending=False); print('label colours', len(s), '| most common:'); print((100*s/s.sum()).head(12).round(4).to_string())
for p in files:
    if p.suffix == '.xlsx':
        try: x = pd.read_excel(p); print(p.name, x.shape, list(x.columns)); print({c: x[c].value_counts().to_dict() for c in x.columns if x[c].nunique() < 8})
        except Exception as e: print(p.name, type(e).__name__, e)
'''
code = lambda s: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.rstrip('\n').splitlines(True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pd13: Fundus-AVSeg download and check (CPU, internet on)\n', 'Data: doi 10.6084/m9.figshare.27938034, CC BY 4.0.']}, code(C)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
(ROOT/'notebooks'/'pd13_avseg_fetch_cpu.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
