"""Builds notebooks/pc03_fives_gpu.ipynb (Paper C experiment C on FIVES). Reuses PC01 cells 2 (recolor module) and 3 (AutoMorph setup) verbatim."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
pc01 = json.load(open(ROOT/'notebooks'/'pc01_pilot_gpu.ipynb'))
src01 = [''.join(c['source']) for c in pc01['cells'] if c['cell_type'] == 'code']
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})
md("""# PC03 - Paper C experiment C: AutoMorph vs manual vessel tracing on FIVES (GPU)
Pre-registered (Section 7). FIVES (Jin et al. 2022, CC BY 4.0; Kaggle copy nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation), all 800 images (train 600 + test 200), not in AutoMorph's training data.
AutoMorph commit 9a953e5, every image segmented (M1 grade recorded). Manual masks are aligned to AutoMorph's M0 crop with AutoMorph's own `fundus_prep.process_without_gb(img, label)`.
Per image, inside the M0 field of view: Dice, sensitivity, specificity; vessel density and box-counting fractal dimension of the AutoMorph map and of the manual mask (same code for both); background colour (median CIE Lab, mean linear RGB) with the RPS mask built from the MANUAL vessel mask + AutoMorph disc (so segmentation errors cannot leak into the pigment score). RPS itself is applied later with the PCA frozen on BRSET P0 in PC01.
DR HAGIS is not included (no clean Kaggle copy found; its AutoMorph-training status is unconfirmed). Inputs: fundus-image-dataset-for-vessel-segmentation. GPU T4 x2, internet ON.""")
code(r'''# Cell 1 - setup and file list
import os, sys, json, time, glob, shutil, subprocess, pathlib, threading, queue, traceback, io
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600
WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pc03_outputs'; OUT.mkdir(exist_ok=True)
ORIG = sorted(glob.glob('/kaggle/input/**/Original/*.png', recursive=True))
GT = {('train' if '/train/' in p else 'test', pathlib.Path(p).name): p for p in glob.glob('/kaggle/input/**/Ground truth/*.png', recursive=True)}
F = pd.DataFrame({'path': ORIG}); F['file'] = F.path.map(lambda p: pathlib.Path(p).name); F['split'] = F.path.map(lambda p: 'train' if '/train/' in p else 'test')
F['uid'] = F.split.str[:2] + '_' + F.file.str.replace('.png', '', regex=False)   # unique across train/test
F['category'] = F.file.str.extract(r'_([A-Z])\.png$')[0]; F['gt_path'] = [GT.get((sp, f)) for sp, f in zip(F['split'], F['file'])]
print('images', len(F), F.split.value_counts().to_dict(), F.category.value_counts().to_dict(), '| with GT', int(F['gt_path'].notna().sum()))
print('example', F.iloc[0].to_dict())
F.to_csv(OUT/'fives_files.csv', index=False)''')
code(src01[1])   # recolor module (only background_mask / median_lab / srgb_to_linear are used here)
code(src01[2])   # AutoMorph setup with M1 patch
code(r'''# Cell 4 - metrics and runner
sys.path.insert(0, str(WORKERS[0][1]/'M0_Preprocess')); import fundus_prep as FP
def box_fd(b):
    b = b.astype(bool); n = 2**int(np.floor(np.log2(min(b.shape)))); b = b[:n, :n]
    sizes = 2**np.arange(1, int(np.log2(n)) - 1); counts = []
    for s in sizes:
        counts.append(np.count_nonzero(b.reshape(n//s, s, n//s, s).any(axis=(1, 3))))
    counts = np.array(counts, float); ok = counts > 0
    return float(-np.polyfit(np.log(sizes[ok]), np.log(counts[ok]), 1)[0]) if ok.sum() >= 3 else np.nan
def metrics(row, Rr):
    s = pathlib.Path(row.file).stem; uid = row.uid
    img = FP.imread(row.path); gt = np.array(Image.open(row.gt_path).convert('L')) > 127
    r_img, borders, fovm, lab, *_ = FP.process_without_gb(img.copy(), (gt*255).astype(np.uint8), [], [], [])
    m0 = np.array(Image.open(Rr/'M0/images'/(uid+'.png')).convert('RGB'))
    am = np.array(Image.open(Rr/'M2/binary_vessel/raw_binary'/(uid+'.png')).convert('L')) > 0
    disc = np.array(Image.open(Rr/'M2/optic_disc_cup/raw'/(uid+'.png')).convert('L')) > 0
    H, W = m0.shape[:2]; fix = lambda m: m if m.shape == (H, W) else (np.array(Image.fromarray(m.astype(np.uint8)*255).resize((W, H), Image.NEAREST)) > 0)
    man = fix(lab > 127); fov = fix(fovm > 0) & (m0.mean(2) > 15); am = fix(am); disc = fix(disc)
    tp = np.count_nonzero(am & man & fov); fp = np.count_nonzero(am & ~man & fov); fn = np.count_nonzero(~am & man & fov); tn = np.count_nonzero(~am & ~man & fov)
    bg = R.background_mask(m0, man, disc) & fov; lin = R.srgb_to_linear(m0)
    Lm, a_, b_ = R.median_lab(m0, bg); mu = lin[bg].mean(0)
    return {'uid': uid, 'file': row.file, 'split': row.split, 'category': row.category, 'h': H, 'w': W, 'shape_match': int(r_img.shape[:2] == (H, W)),
            'dice': 2*tp/(2*tp+fp+fn) if (2*tp+fp+fn) else np.nan, 'sens': tp/(tp+fn) if (tp+fn) else np.nan, 'spec': tn/(tn+fp) if (tn+fp) else np.nan,
            'vd_am': (tp+fp)/fov.sum(), 'vd_man': (tp+fn)/fov.sum(), 'fd_am': box_fd(am & fov), 'fd_man': box_fd(man & fov),
            'L': Lm, 'a': a_, 'b': b_, 'lin_r': mu[0], 'lin_g': mu[1], 'lin_b': mu[2], 'bg_frac': float(bg.mean())}
SKIP = ['uncertainty', 'binary_vessel/raw/', 'binary_vessel/resize/']
ROWS = []; status = []; lock = threading.Lock()
def run(tasks):
    q = queue.Queue()
    for t in tasks: q.put(t)
    def worker(g, am):
        while True:
            done = [s for s in status if s['n'] > 0]; per = np.mean([s['sec']/s['n'] for s in done]) if done else 13.0
            try: sub, cdir = q.get_nowait()
            except queue.Empty: break
            if time.time()-T_START + 1.3*per*len(sub) > BUDGET_S: print(f'gpu{g}: budget stop before {cdir.name}', flush=True); break
            t0 = time.time(); rc = None; err = ''; nok = 0
            try:
                img = am/'images'
                if img.exists(): shutil.rmtree(img)
                img.mkdir()
                for r in sub.itertuples(): shutil.copy(r.path, img/(r.uid+'.png'))
                subprocess.run([sys.executable, 'generate_resolution.py'], cwd=am, capture_output=True)
                with open(cdir.parent/f'{cdir.name}.log', 'w') as f:
                    rc = subprocess.run(['bash', 'run.sh', '--no_feature'], cwd=am, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))).returncode
                Rr = am/'Results'; cdir.mkdir(parents=True, exist_ok=True)
                for p in glob.glob(str(Rr/'M1/*.csv')) + [str(Rr/'M0/crop_info.csv')]:
                    if os.path.exists(p): shutil.copy(p, cdir/os.path.basename(p))
                for d in ['M2/binary_vessel/raw_binary', 'M2/optic_disc_cup/raw']:
                    if (Rr/d).exists(): shutil.copytree(Rr/d, cdir/d, dirs_exist_ok=True)
                for r in sub.itertuples():
                    try: m = metrics(r, Rr); nok += 1
                    except Exception as e: m = {'uid': r.uid, 'file': r.file, 'error': repr(e)[:200]}
                    with lock: ROWS.append(m)
            except Exception: err = traceback.format_exc()[-600:]
            with lock:
                status.append({'chunk': cdir.name, 'gpu': g, 'n': len(sub), 'rc': rc, 'n_metrics': nok, 'sec': round(time.time()-t0, 1), 'error': err})
                pd.DataFrame(status).to_csv(OUT/'status.csv', index=False); pd.DataFrame(ROWS).to_csv(OUT/'fives_metrics.csv', index=False)
                print({k: v for k, v in status[-1].items() if k != 'error'}, f'| session {(time.time()-T_START)/3600:.2f} h', flush=True)
                if err: print('ERROR:', err, flush=True)
    ths = [threading.Thread(target=worker, args=w) for w in WORKERS]
    for t in ths: t.start(); time.sleep(20)
    for t in ths: t.join()
print('ready')''')
code(r'''# Cell 5 - run all 800 in chunks of 100
TASKS = [(F.iloc[s:s+100], OUT/f'chunk{s//100:02d}') for s in range(0, len(F), 100)]
run(TASKS)
M = pd.DataFrame(ROWS); print('metric rows', len(M), '| errors', int(M['error'].notna().sum()) if 'error' in M else 0, '| session h', round((time.time()-T_START)/3600, 2), flush=True)
if 'error' in M and M['error'].notna().any(): print(M['error'].dropna().head(5).tolist())''')
code(r'''# Cell 6 - descriptive summary (aggregates only; RPS applied later with the frozen BRSET PCA)
try:
    M = pd.DataFrame(ROWS); M = M[M.get('dice').notna()] if 'dice' in M else M
    print(M.groupby('category')[['dice','sens','spec','vd_am','vd_man','fd_am','fd_man','L','a','b']].agg(['mean','std']).round(4).T.to_string())
    print('overall', M[['dice','sens','spec']].describe().round(4).to_string())
    print('shape_match all:', bool(M.shape_match.all()), '| L* range', round(M.L.min(), 2), round(M.L.max(), 2), '| a*', round(M.a.min(), 2), round(M.a.max(), 2), '| b*', round(M.b.min(), 2), round(M.b.max(), 2))
    gr = pd.concat([pd.read_csv(p) for p in glob.glob(str(OUT/'chunk*/results_ensemble.csv'))]); print('M1 grades', gr.Prediction.value_counts().to_dict())
    print('GPU s per image per GPU', round(pd.DataFrame(status).sec.sum()/pd.DataFrame(status).n.sum(), 2))
    for g, am in WORKERS: shutil.rmtree(am, ignore_errors=True)
    shutil.rmtree(WORK/'AutoMorph_src', ignore_errors=True)
    print('TOTAL session h', round((time.time()-T_START)/3600, 2))
except Exception: traceback.print_exc()''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc03_fives_gpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written', len(cells), 'cells')
