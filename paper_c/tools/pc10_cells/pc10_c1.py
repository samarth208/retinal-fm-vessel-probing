# Cell 1 - setup: inputs, AutoMorph code (9a953e5), file table
import os, sys, glob, json, time, shutil, subprocess, traceback, ast, pathlib
import numpy as np, pandas as pd, cv2
from PIL import Image
from skimage import io, measure
from skimage.morphology import remove_small_objects, skeletonize
T0 = time.time(); INP = '/kaggle/input'; WORK = '/kaggle/working'; OUT = f'{WORK}/pc10_outputs'; os.makedirs(OUT, exist_ok=True)
def gl(p):
    r = sorted(glob.glob(f'{INP}/**/{p}', recursive=True)); print(p, len(r), r[:2]); return r
P3 = gl('pc03_outputs')[0]; PC1 = gl('pc01_outputs')[0]
CAL0 = json.load(open(PC1+'/calibration.json')); MARG = json.load(open(PC1+'/margins.json'))
F = pd.read_csv(P3+'/fives_files.csv'); M = pd.read_csv(P3+'/fives_metrics.csv')
if not os.path.exists(F.path.iloc[0]):   # dataset mount path may differ between sessions: re-locate by split/folder/file
    root = gl('fundus-image-dataset-for-vessel-segmentation')[0]
    fix = lambda p: os.path.join(root, *pathlib.Path(p).parts[-3:])
    F['path'] = F.path.map(fix); F['gt_path'] = F.gt_path.map(fix)
print('files', len(F), '| exist', int(F.path.map(os.path.exists).sum()), int(F.gt_path.map(os.path.exists).sum()), '| metric rows', len(M))
CH = sorted(glob.glob(P3+'/chunk[0-9][0-9]')); loc = {}
for c in CH:
    for f in os.listdir(c+'/M2/binary_vessel/raw_binary'): loc[f[:-4]] = c
CROP = pd.concat([pd.read_csv(c+'/crop_info.csv') for c in CH if os.path.exists(c+'/crop_info.csv')], ignore_index=True).drop_duplicates('Name')
QP = [p for c in CH for p in glob.glob(c+'/*.csv') if os.path.basename(p) != 'crop_info.csv']
Q = None
for p in QP:
    t = pd.read_csv(p)
    if 'Prediction' in t.columns: Q = t if Q is None else pd.concat([Q, t], ignore_index=True)
print('chunks', len(CH), '| raw_binary', len(loc), '| crop_info rows', len(CROP), '| M1 rows', 0 if Q is None else len(Q), '| M1 files', sorted({os.path.basename(p) for p in QP}))
AM = f'{WORK}/AutoMorph'
if not os.path.exists(AM):
    r = subprocess.run(['git','clone','--filter=blob:none','--sparse','https://github.com/rmaphoh/AutoMorph.git',AM],capture_output=True,text=True); print('clone', r.returncode)
    subprocess.run(['git','-C',AM,'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)
    r = subprocess.run(['git','-C',AM,'sparse-checkout','set','--no-cone','/M3_feature_whole_pic/','/M2_lwnet_disc_cup/generate_av_results.py','/M0_Preprocess/fundus_prep.py'],capture_output=True,text=True); print('sparse', r.returncode)
print('AutoMorph', subprocess.run(['git','-C',AM,'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip())
_src = open(AM+'/M2_lwnet_disc_cup/generate_av_results.py').read()
ODC_CODE = compile(ast.Module(body=[n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name in ('intersection','optic_disc_centre')], type_ignores=[]), 'generate_av_results.py', 'exec')
sys.path.insert(0, AM+'/M0_Preprocess'); import fundus_prep as FP
SCRIPTS = [('M3_feature_whole_pic/retipy','create_datasets_macular_centred.py','Macular_centred','Macular_Measurement.csv'),
           ('M3_feature_whole_pic/retipy','create_datasets_disc_centred.py','Disc_centred','Disc_Measurement.csv')]
print('setup done', round(time.time()-T0, 1), 's', flush=True)
