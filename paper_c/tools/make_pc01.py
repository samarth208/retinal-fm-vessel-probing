"""Builds notebooks/pc01_pilot_gpu.ipynb (Paper C, experiment B stage 1 + 50-image pilot). Run from Paper_C/."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
RECOLOR = (ROOT/'tools'/'recolor.py').read_text()
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s})

md("""# PC01 - Paper C experiment B: stage 1 (P0 for 300 BRSET images) + 50-image recolouring pilot (GPU)
Pre-registered in `paper_c/docs/preregistration.md` (v1 2026-12-05 15:49 PST, Amendment 1 15:52 PST). No recoloured image existed before this run.
Stage 1: pipeline control P0 (decode, linear, identity, sRGB, uint8, JPEG q95 4:4:4) for the 300 experiment-B images -> AutoMorph M0-M2 on every input (M1 grade recorded, segmentation forced for all) -> background colour stats with each P0's own masks.
Calibration (CPU, inside this run, uses ORIGINAL-image colour only): frozen RPS PCA, melanin d0 for +1/+2/+3 SD chromatic projection, lens s from the age difference, empirical E direction, pooled noise (a, b), per-image gain for G3/H3.
Stage 2: 8 recoloured conditions (M1 M2 M3 LY G3 H3 N3 E) for the first 50 images -> AutoMorph -> colour stats with the P0 masks.
M3 features are computed later on CPU (PC02). Inputs: BRSET, brset-baseline, pb02d-v3-features-cpu-shard0..3, pb02d-v3-rel-features-cpu. Accelerator GPU T4 x2, internet ON. Budget guard 9.0 h.""")

code(r'''# Cell 1 - setup, experiment-B sample (pre-registered rule), equivalence margins from Paper B data
import os, sys, json, time, glob, shutil, subprocess, pathlib, threading, queue, traceback, io
import numpy as np, pandas as pd
from PIL import Image
T_START = time.time(); BUDGET_S = 9.0*3600
WORK = pathlib.Path('/kaggle/working'); OUT = WORK/'pc01_outputs'; OUT.mkdir(exist_ok=True)
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, flush=True)
IMAGES_DIR = glob.glob('/kaggle/input/**/fundus_photos', recursive=True)[0]
INDEX_CSV = glob.glob('/kaggle/input/**/brset_index.csv', recursive=True)[0]
LABELS_CSV = sorted(glob.glob('/kaggle/input/**/labels*.csv', recursive=True))
print('images', IMAGES_DIR, '| index', INDEX_CSV, '| labels candidates', LABELS_CSV)
idx = pd.read_csv(INDEX_CSV).reset_index(drop=True)
adequate = idx[idx['quality'].astype(str).str.lower().str.startswith('adequate')]
superset = adequate.sample(n=6000, random_state=2026).reset_index(drop=True)
main = superset.iloc[:2500].copy()
print('first 5 superset ids:', list(superset.image_id[:5]))
assert list(superset.image_id[:5]) == ['img09189','img13153','img15969','img12973','img00382']
def stem(n): return os.path.basename(str(n)).rsplit('.', 1)[0]
def base_id(n): return stem(n).split('__')[0]
def variant(n):
    s = stem(n); return s.split('__')[1] if '__' in s else 'orig'
AMDS = [pathlib.Path(p) for p in sorted(glob.glob('/kaggle/input/**/pb02c_outputs', recursive=True))]
print('Paper B feature shards', len(AMDS))
feat = pd.concat([pd.read_csv(a/'ALL_Macular_Features.csv') for a in AMDS], ignore_index=True); feat['image_id'] = feat['Name'].map(base_id)
qq = pd.concat([pd.read_csv(a/'ALL_results_ensemble.csv') for a in AMDS], ignore_index=True); qq['image_id'] = qq['Name'].map(base_id)
reject = set(qq[qq['Prediction'].astype(int)==2].image_id)
orig = feat.drop_duplicates('image_id').set_index('image_id')
PRIM = {'vessel_density':'Vessel_density','fractal_dimension':'Fractal_dimension','mean_width':'Average_width','arteriolar_width':'Artery_Average_width','venular_width':'Vein_Average_width'}
SEC = {'arteriolar_tortuosity':'Artery_Distance_tortuosity','venular_tortuosity':'Vein_Distance_tortuosity','arteriolar_fd':'Artery_Fractal_dimension','venular_fd':'Vein_Fractal_dimension','crae':'CRAE_Knudtson_zone_b','crve':'CRVE_Knudtson_zone_b'}
ALLT = {**PRIM, **SEC}
ana = main[~main.image_id.isin(reject) & main.image_id.isin(orig.index)].reset_index(drop=True)
print('analysis images', len(ana), '(Paper B: 2425)')
Yo = pd.DataFrame({k: pd.to_numeric(ana.image_id.map(orig[c]), errors='coerce').values for k, c in ALLT.items()}, index=ana.image_id)
nonmiss = Yo[list(PRIM)].notna().all(1).values
B = ana[nonmiss].iloc[:300].reset_index(drop=True); PILOT = B.iloc[:50].reset_index(drop=True)
print('experiment-B sample', len(B), B.camera.value_counts().to_dict(), '| pilot', len(PILOT), PILOT.camera.value_counts().to_dict())
B[['image_id','patient_id','camera']].to_csv(OUT/'b_sample.csv', index=False)  # stays on Kaggle (BRSET DUA)
BOUNDS, SDB = {}, {}
for k in ALLT:
    y = Yo[k]; med = y.median(); mad = (y-med).abs().median()
    lo, hi = (med-5*1.4826*mad, med+5*1.4826*mad) if mad > 0 else (-np.inf, np.inf); BOUNDS[k] = (float(lo), float(hi))
    SDB[k] = float(y[(y >= lo) & (y <= hi)].std())
rp = []
for p in sorted(glob.glob('/kaggle/input/**/pb02crel_outputs/ALL_Macular_Features.csv', recursive=True)):
    d = pd.read_csv(p)
    if len(d): rp.append(d)
rel = pd.concat(rp, ignore_index=True); rel['image_id'] = rel['Name'].map(base_id); rel['variant'] = rel['Name'].map(variant); rel = rel.drop_duplicates(['image_id','variant'])
MARG = {}
for k, c in ALLT.items():
    lo, hi = BOUNDS[k]; w = rel.pivot(index='image_id', columns='variant', values=c).apply(pd.to_numeric, errors='coerce')
    w = w.where((w >= lo) & (w <= hi))
    diffs = np.concatenate([(w[v]-w['orig']).dropna().values for v in ['reenc','hflip','rot3'] if v in w])
    MARG[k] = {'m_rep': float(diffs.std(ddof=1)/np.sqrt(2)), 'n_diffs': int(len(diffs)), 'sd_between': SDB[k], 'm_bio': 0.2*SDB[k], 'bounds': BOUNDS[k]}
print(pd.DataFrame(MARG).T[['m_rep','n_diffs','sd_between','m_bio']].round(5).to_string())
json.dump(MARG, open(OUT/'margins.json','w'), indent=1)
labels = None
for p in LABELS_CSV:
    try:
        t = pd.read_csv(p)
        if 'patient_age' in t.columns and 'image_id' in t.columns: labels = t; print('labels file', p, t.shape); break
    except Exception: pass
AGE = B.image_id.map(labels.set_index('image_id')['patient_age']).astype(float) if labels is not None else pd.Series(np.nan, index=B.index)
print('age available for', int(AGE.notna().sum()), 'of', len(B), '| >=70:', int((AGE>=70).sum()), '| <=40:', int((AGE<=40).sum()), flush=True)''')

code("# Cell 2 - recolouring module (identical to paper_c/tools/recolor.py, mock-tested)\n" +
     "open('/kaggle/working/recolor.py','w').write(" + repr(RECOLOR) + ")\nsys.path.insert(0, '/kaggle/working')\nimport recolor as R\nprint('recolor loaded; MEL_REL', R.MEL_REL.round(3), 'LENS_REL', R.LENS_REL.round(4), 'JPEG', R.JPEG_KW)")

code(r'''# Cell 3 - AutoMorph (commit check), two working copies (one per T4), M1 patched so EVERY input is segmented
src = WORK/'AutoMorph_src'
if not src.exists():
    r = subprocess.run(['git','clone','https://github.com/rmaphoh/AutoMorph.git',str(src)],capture_output=True,text=True); print('clone rc', r.returncode, r.stderr[-200:])
subprocess.run(['git','-C',str(src),'checkout','-q','9a953e5edfa419b454e9fb7b06235eb413828d05'], check=True)
subprocess.run([sys.executable,'-m','pip','install','-q','efficientnet_pytorch==0.7.1','--no-deps'])
COMMIT = subprocess.run(['git','-C',str(src),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(); print('AutoMorph commit', COMMIT)
assert COMMIT == '9a953e5edfa419b454e9fb7b06235eb413828d05'
OLD = "        shutil.copy(name_list[i], f'{AUTOMORPH_DATA}/Results/M1/Bad_quality/')\n"
NEW = OLD + "        shutil.copy(name_list[i], f'{AUTOMORPH_DATA}/Results/M1/Good_quality/')  # Paper C: segment every input; grade kept in results_ensemble.csv\n"
WORKERS = []
for g in [0, 1]:
    d = WORK/f'AM_gpu{g}'
    if not d.exists(): subprocess.run(['cp','-a',str(src),str(d)], check=True)
    for sh in ['M1_Retinal_Image_quality_EyePACS/test_outside.sh','M2_Vessel_seg/test_outside.sh','M2_Artery_vein/test_outside.sh']:
        subprocess.run(['sed','-i','-E','s/CUDA_VISIBLE_DEVICES=[^ ]+ //', str(d/sh)], check=True)
    mq = d/'M1_Retinal_Image_quality_EyePACS/merge_quality_assessment.py'; txt = mq.read_text()
    assert txt.count(OLD) == 1, 'merge_quality patch anchor not found exactly once'
    mq.write_text(txt.replace(OLD, NEW)); print(f'gpu{g}: M1 patched ->', mq.read_text().count('Paper C: segment every input'), 'patch line')
    WORKERS.append((g, d))
import torch; print('GPUs visible:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], flush=True)''')

code(r'''# Cell 4 - image generation, chunk runner, inline colour statistics
def orig_lin(iid):
    return R.srgb_to_linear(np.array(Image.open(os.path.join(IMAGES_DIR, f'{iid}.jpg')).convert('RGB')))
FOV_T = float(R.srgb_to_linear(np.array([15], np.uint8))[0])
def fov_mask(lin): return R.luminance(lin) > FOV_T
CAL = {}   # filled by the calibration cell
def make_bytes(iid, cond, seed):
    lin = orig_lin(iid); fv = fov_mask(lin)[..., None]   # noise only inside the FOV (black border stays black)
    nz = lambda t: R.noise_field(lin, t, CAL['a'], CAL['b'], seed)*fv
    if cond == 'P0': u8 = R.render(lin, np.ones(3))
    elif cond in ('M1','M2','M3','LY','E'):
        t = np.array(CAL['T'][cond]); u8 = R.render(lin, t, nz(t))
    elif cond == 'G3':
        t = np.full(3, CAL['gain'][iid]); u8 = R.render(lin, t, nz(t))
    elif cond == 'H3':
        u8 = R.render(lin, np.array(CAL['T']['M3'])/CAL['gain'][iid])
    elif cond == 'N3':
        u8 = R.render(lin, np.ones(3), nz(np.array(CAL['T']['M3'])))
    else: raise ValueError(cond)
    return R.jpeg_bytes(u8), float((u8 == 255).mean())
SKIP = ['uncertainty', 'binary_vessel/raw/', 'binary_vessel/resize/']
def save_chunk(am, cdir):
    Rr = am/'Results'; saved = []
    for rel in ['M0/crop_info.csv'] + [p.replace(str(Rr)+'/','') for p in glob.glob(str(Rr/'M1/*.csv'))]:
        if (Rr/rel).exists(): (cdir/rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy(Rr/rel, cdir/rel); saved.append(rel)
    for d in sorted(glob.glob(str(Rr/'M2/*/*'))):
        rel = d.replace(str(Rr)+'/','')
        if not os.path.isdir(d) or any(s in rel+'/' for s in SKIP): continue
        shutil.copytree(d, cdir/rel, dirs_exist_ok=True); saved.append(rel)
    return saved
def _mask(png, shape):
    m = np.array(Image.open(png).convert('L')) > 0
    if m.shape != shape: m = np.array(Image.fromarray(m.astype(np.uint8)*255).resize(shape[::-1], Image.NEAREST)) > 0; return m, 1
    return m, 0
def colour_stats(m0_png, vessel_png, disc_png):
    u8 = np.array(Image.open(m0_png).convert('RGB'))
    ves, r1 = _mask(vessel_png, u8.shape[:2]); disc, r2 = _mask(disc_png, u8.shape[:2])
    bg = R.background_mask(u8, ves, disc) & (u8.mean(2) > 15); lin = R.srgb_to_linear(u8)   # FOV restriction (Amendment 2)
    Lm, am_, bm = R.median_lab(u8, bg); mu = lin[bg].mean(0)
    return {'L': Lm, 'a': am_, 'b': bm, 'lin_r': mu[0], 'lin_g': mu[1], 'lin_b': mu[2], 'bg_frac': float(bg.mean()), 'mask_resized': r1+r2, 'h': u8.shape[0], 'w': u8.shape[1]}
def nf(p): return len(os.listdir(p)) if os.path.isdir(p) else 0
STAT_ROWS = []; status = []; lock = threading.Lock()
def run_tasks(tasks, stage, p0_dir_of=None):
    q = queue.Queue()
    for t in tasks: q.put(t)
    def worker(g, am):
        while True:
            done = [s for s in status if s['n_inputs'] > 0]
            per_input = np.mean([s['sec']/s['n_inputs'] for s in done]) if done else 13.0
            try: items, cdir = q.get_nowait()
            except queue.Empty: break
            if time.time()-T_START + 1.3*per_input*len(items) > BUDGET_S:
                print(f'gpu{g}: budget would be exceeded, not starting {cdir.name}', flush=True); break
            t0 = time.time(); rc = None; err = ''; chk = {}; clip = []
            try:
                img = am/'images'
                if img.exists(): shutil.rmtree(img)
                img.mkdir()
                for iid, cond, seed in items:
                    by, cf = make_bytes(iid, cond, seed); (img/f'{iid}__{cond}.jpg').write_bytes(by); clip.append(cf)
                subprocess.run([sys.executable,'generate_resolution.py'], cwd=am, capture_output=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
                with open(cdir.parent/f'{cdir.name}.log','w') as f:
                    rc = subprocess.run(['bash','run.sh','--no_feature'], cwd=am, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
                cdir.mkdir(parents=True, exist_ok=True); save_chunk(am, cdir)
                Rr = am/'Results'
                for (iid, cond, seed), cf in zip(items, clip):
                    s = f'{iid}__{cond}'; row = {'image_id': iid, 'cond': cond, 'clip_frac': cf, 'chunk': cdir.name}
                    try:
                        mdir = p0_dir_of[iid] if p0_dir_of else cdir; mstem = f'{iid}__P0'
                        row.update(colour_stats(Rr/'M0/images'/(s+'.png'), mdir/'M2/binary_vessel/raw_binary'/(mstem+'.png'), mdir/'M2/optic_disc_cup/raw'/(mstem+'.png')))
                    except Exception as e: row['stat_error'] = repr(e)[:200]
                    with lock: STAT_ROWS.append(row)
                chk = {'n_quality_rows': len(pd.read_csv(cdir/'M1/results_ensemble.csv')) if (cdir/'M1/results_ensemble.csv').exists() else 0,
                       'n_skel': nf(cdir/'M2/binary_vessel/macular_centred_binary_skeleton'), 'n_av_proc': nf(cdir/'M2/artery_vein/macular_centred_artery_process'),
                       'n_resize_binary': nf(cdir/'M2/binary_vessel/resize_binary'), 'n_raw_binary': nf(cdir/'M2/binary_vessel/raw_binary'), 'n_disc_raw': nf(cdir/'M2/optic_disc_cup/raw')}
            except Exception: err = traceback.format_exc()[-600:]
            with lock:
                status.append({'stage': stage, 'chunk': cdir.name, 'gpu': g, 'n_inputs': len(items), 'rc': rc, 'sec': round(time.time()-t0,1), **chk, 'error': err})
                pd.DataFrame(status).to_csv(OUT/'status.csv', index=False); pd.DataFrame(STAT_ROWS).to_csv(OUT/'colour_stats.csv', index=False)
                print({k: v for k, v in status[-1].items() if k != 'error'}, f'| session {(time.time()-T_START)/3600:.2f} h', flush=True)
                if err: print('ERROR:', err, flush=True)
    ths = [threading.Thread(target=worker, args=w) for w in WORKERS]
    for t in ths: t.start(); time.sleep(20)
    for t in ths: t.join()
print('runner ready')''')

code(r'''# Cell 5 - STAGE 1: P0 for all 300 experiment-B images (2 chunks of 150, one per GPU)
SEED = {iid: 11 + i for i, iid in enumerate(B.image_id)}
S1 = [([(iid, 'P0', SEED[iid]) for iid in B.image_id[s:s+150]], OUT/f's1_chunk{s//150:02d}') for s in range(0, 300, 150)]
run_tasks(S1, 'stage1')
st = pd.DataFrame(STAT_ROWS); p0 = st[st.cond=='P0'].copy()
print('stage 1 done: P0 colour rows', len(p0), '| with stats', int(p0['L'].notna().sum()) if 'L' in p0 else 0, '| stat errors', int(p0['stat_error'].notna().sum()) if 'stat_error' in p0 else 0, '| session h', round((time.time()-T_START)/3600, 2), flush=True)
if 'stat_error' in p0 and p0['stat_error'].notna().any(): print('first stat errors:', p0['stat_error'].dropna().head(3).tolist())
P0DIR = {}
for items, cdir in S1:
    for iid, _, _ in items: P0DIR[iid] = cdir''')

code(r'''# Cell 6 - CALIBRATION (original-image colour only; no recoloured image exists yet)
p0 = pd.DataFrame(STAT_ROWS); p0 = p0[(p0.cond=='P0') & p0['L'].notna()].drop_duplicates('image_id').set_index('image_id')
p0 = p0.loc[[i for i in B.image_id if i in p0.index]]
bb = B.set_index('image_id'); p0['camera'] = bb.loc[p0.index, 'camera'].values
p0['age'] = AGE.set_axis(B.image_id).loc[p0.index].values
rps = R.RPS().fit(p0[['a','b']].values); p0['rps'] = rps(p0[['a','b']].values)
CAL['pca_components'] = rps.pca.components_.tolist(); CAL['pca_mean'] = rps.pca.mean_.tolist(); CAL['pca_evr'] = rps.pca.explained_variance_ratio_.tolist()
tert = pd.qcut(p0['rps'], 3, labels=[0, 1, 2]).astype(int)
L_low, L_high = p0.loc[tert==0, 'L'].mean(), p0.loc[tert==2, 'L'].mean()
PIG_SIGN = 1.0 if L_high < L_low else -1.0
p0['pig'] = PIG_SIGN*p0['rps']; CAL['pig_sign'] = PIG_SIGN; CAL['rps_sd'] = float(p0['rps'].std())
X = np.log(p0[['lin_r','lin_g','lin_b']].values)
pm = R.proj_melanin(X); CAL['proj_mel_sd'] = float(pm.std())
D0 = {f'M{k}': float(R.d0_for_shift(k, pm.std())) for k in (1, 2, 3)}; CAL['d0'] = D0
T = {c: R.t_melanin(d).tolist() for c, d in D0.items()}
pl = R.proj_lens(X); diffs, wts = [], []
for cam, grp in p0.assign(pl=pl).groupby('camera'):
    o, y = grp.loc[grp.age >= 70, 'pl'], grp.loc[grp.age <= 40, 'pl']
    print('lens', cam, 'n old', len(o), 'n young', len(y))
    if len(o) >= 3 and len(y) >= 3: diffs.append(o.mean()-y.mean()); wts.append(len(grp))
lens_shift = float(np.average(diffs, weights=wts)) if diffs else float('nan')
S_LENS = float(R.s_for_shift(lens_shift)) if (np.isfinite(lens_shift) and lens_shift > 0) else 1.0
CAL['lens_shift'] = lens_shift; CAL['s_lens'] = S_LENS; T['LY'] = R.t_lens(S_LENS).tolist()
tp = pd.qcut(p0['pig'], 3, labels=[0, 1, 2]).astype(int); dl, wl, drps = [], [], []
for cam in p0.camera.unique():
    m = (p0.camera==cam).values; hi, lo = m & (tp.values==2), m & (tp.values==0)
    print('E', cam, 'n high', int(hi.sum()), 'n low', int(lo.sum()))
    if hi.sum() >= 3 and lo.sum() >= 3:
        dl.append(X[hi].mean(0)-X[lo].mean(0)); wl.append(m.sum()); drps.append(p0['rps'].values[hi].mean()-p0['rps'].values[lo].mean())
logTE = np.average(np.array(dl), axis=0, weights=wl); T['E'] = np.exp(logTE).tolist()
CAL['E_logT'] = logTE.tolist(); CAL['E_rps_target'] = float(np.average(drps, weights=wl))
melv = -R.MEL_REL; cu = lambda v: (np.asarray(v)-np.mean(v))
CAL['cos_E_melanin_full'] = float(logTE@melv/np.linalg.norm(logTE)/np.linalg.norm(melv))
CAL['cos_E_melanin_chroma'] = float(cu(logTE)@cu(melv)/np.linalg.norm(cu(logTE))/np.linalg.norm(cu(melv)))
def _pairs():
    for iid in PILOT.image_id:
        lin = orig_lin(iid); yield lin, fov_mask(lin)
A_, B_ = R.estimate_noise_pooled(_pairs())
CAL['a'] = A_; CAL['b'] = B_
CAL['gain'] = {}
for iid in PILOT.image_id:
    lin = orig_lin(iid); fv = fov_mask(lin); Y0 = R.luminance(lin[fv]).mean(); YM = R.luminance((lin*np.array(T['M3']))[fv]).mean(); CAL['gain'][iid] = float(YM/Y0)
CAL['T'] = T
summ = {k: (np.round(v, 7).tolist() if isinstance(v, np.ndarray) else v) for k, v in CAL.items() if k != 'gain'}
summ['gain_median'] = float(np.median(list(CAL['gain'].values()))); summ['gain_range'] = [float(min(CAL['gain'].values())), float(max(CAL['gain'].values()))]
summ['n_p0_with_stats'] = int(len(p0)); summ['rps_by_camera_mean'] = p0.groupby('camera')['rps'].mean().round(3).to_dict()
summ['L_by_rps_tertile'] = {int(k): round(float(v), 2) for k, v in p0.groupby(tert)['L'].mean().items()}
summ['corr_rps_L'] = float(np.corrcoef(p0['rps'], p0['L'])[0, 1])
print(json.dumps(summ, indent=1, default=float), flush=True)
json.dump(summ, open(OUT/'calibration.json','w'), indent=1, default=float)''')

code(r'''# Cell 7 - STAGE 2: 8 recoloured conditions for the 50 pilot images (chunks of 12 images x 8 = 96 inputs)
CONDS = ['M1','M2','M3','LY','G3','H3','N3','E']
pil = list(PILOT.image_id)
S2 = [([(iid, c, SEED[iid]) for iid in pil[s:s+12] for c in CONDS], OUT/f's2_chunk{s//12:02d}') for s in range(0, len(pil), 12)]
print('stage 2 tasks', len(S2), 'inputs', sum(len(i) for i, _ in S2), flush=True)
run_tasks(S2, 'stage2', p0_dir_of=P0DIR)
print('stage 2 done | session h', round((time.time()-T_START)/3600, 2), flush=True)''')

code(r'''# Cell 8 - manipulation checks and pilot technical criteria (aggregates only)
try:
    st = pd.DataFrame(STAT_ROWS); st = st[st['L'].notna()].copy()
    st['rps'] = rps(st[['a','b']].values); st['pig'] = CAL['pig_sign']*st['rps']
    base = st[st.cond=='P0'].drop_duplicates('image_id').set_index('image_id')
    rows = []
    for c in ['M1','M2','M3','LY','G3','H3','N3','E']:
        s = st[st.cond==c].drop_duplicates('image_id').set_index('image_id'); ids = s.index.intersection(base.index)
        d_pig = (s.loc[ids,'pig']-base.loc[ids,'pig'])/CAL['rps_sd']; d_L = s.loc[ids,'L']-base.loc[ids,'L']
        rows.append({'cond': c, 'n': len(ids), 'median_dpig_sd': float(d_pig.median()), 'median_dL': float(d_L.median()), 'median_drps_raw': float((s.loc[ids,'rps']-base.loc[ids,'rps']).median()), 'clip_frac_median': float(s.loc[ids,'clip_frac'].median())})
    MC = pd.DataFrame(rows); print(MC.round(4).to_string())
    print('check (a) M3 pigment shift (SD units, + = more pigmented), reported only:', round(MC.set_index('cond').loc['M3','median_dpig_sd'], 3), '| E RPS shift', round(MC.set_index('cond').loc['E','median_drps_raw'], 4), 'vs tertile difference', round(CAL['E_rps_target'], 4))
    # check (b) (Amendment 2): achieved change in log mean linear background colour (P0 masks) vs the intended log transmittance
    lc = ['lin_r','lin_g','lin_b']; okb = {}
    for c, tgt in [('E', np.array(CAL['E_logT'])), ('M3', np.log(np.array(CAL['T']['M3'])))]:
        s = st[st.cond==c].drop_duplicates('image_id').set_index('image_id'); ids = s.index.intersection(base.index)
        got = np.median(np.log(s.loc[ids, lc].values) - np.log(base.loc[ids, lc].values), axis=0)
        okb[c] = bool(np.all(np.abs(got - tgt) <= np.maximum(0.10*np.abs(tgt), 0.02)))
        print(f'check (b) {c}: achieved dlog RGB', got.round(4), 'intended', tgt.round(4), '-> within 10% (or 0.02):', okb[c])
    s2 = pd.DataFrame([s for s in status if s['stage']=='stage2'])
    n_in = int(s2.n_inputs.sum()) if len(s2) else 0; n_sk = int(s2.n_skel.sum()) if 'n_skel' in s2 else 0; n_av = int(s2.n_av_proc.sum()) if 'n_av_proc' in s2 else 0
    print('check (2) segmentation outputs for recoloured copies: skeletons', n_sk, 'A/V process', n_av, 'of', n_in, '->', bool(n_in and min(n_sk, n_av) >= 0.8*n_in))
    allst = pd.DataFrame(status); spi = allst.sec.sum()/allst.n_inputs.sum()
    print('check (3) GPU seconds per input per GPU', round(spi, 2), '(Paper B 12.3; pass if <= 18.45) ->', bool(spi <= 18.45))
    MC.to_csv(OUT/'manipulation_checks.csv', index=False)
    gr = []
    for items, cdir in S1 + S2:
        f = cdir/'M1/results_ensemble.csv'
        if f.exists(): d = pd.read_csv(f); d['cond'] = d['Name'].map(lambda n: stem(n).split('__')[1]); gr.append(d[['cond','Prediction']])
    G = pd.concat(gr); print('M1 grade counts by condition (0 good, 1 usable, 2 reject):\n', pd.crosstab(G.cond, G.Prediction).to_string())
except Exception: traceback.print_exc()''')

code(r'''# Cell 9 - output listing and clean-up
try:
    for p in sorted(os.listdir(OUT)): print(p)
    tot = sum(os.path.getsize(os.path.join(a, f)) for a, _, fs in os.walk(OUT) for f in fs); print('output GB', round(tot/1e9, 3))
    for g, am in WORKERS: shutil.rmtree(am, ignore_errors=True)
    shutil.rmtree(WORK/'AutoMorph_src', ignore_errors=True)
    print('TOTAL session h', round((time.time()-T_START)/3600, 2))
except Exception: traceback.print_exc()''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks').mkdir(exist_ok=True)
(ROOT/'notebooks'/'pc01_pilot_gpu.ipynb').write_text(json.dumps(nb, indent=1))
print('written', len(cells), 'cells')
