"""Mock test of pf10 (fine-tuned check F1) and pf10c on invented data (no real data). A tiny ViT stands in for RETFound and runs on CPU.
Images carry a planted signal (brighter red channel in eyes with retinopathy), so a working pipeline must reach an eye-level AUROC well above 0.5.
Checks: posted-code hash check passes; counts equal the design; no person is in both training and held-out photographs (asserted in the code);
all six quantities reported; parts add up; timing mode computes no score; pf10c combines two datasets with the correct weighted mean."""
import ast, contextlib, io, json, pathlib, shutil, sys, tempfile, time
import numpy as np, pandas as pd, torch, timm
from PIL import Image
H = pathlib.Path(__file__).resolve().parent
code = lambda f: [''.join(c['source']) for c in json.load(open(H / f))['cells'] if c['cell_type'] == 'code']
def load_make(fname):
    t = ast.parse((H / fname).read_text()); ns = {}
    exec(compile(ast.Module([n for n in t.body if isinstance(n, (ast.Import, ast.ImportFrom)) or (isinstance(n, ast.FunctionDef) and n.name == 'make')
                             or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in ('N',))], []), fname, 'exec'), ns)
    ns['H'] = H; return ns
m09, m04 = load_make('mock_test_pf09.py'), load_make('mock_test_pf04.py')
fails = []
def check(name, ok):
    print(('PASS ' if ok else 'FAIL ') + name)
    if not ok: fails.append(name)
def img(path, bright, rng):
    a = np.clip(rng.normal(90, 20, (32, 32, 3)), 0, 255); a[..., 0] += 60 * bright
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(path, quality=90)
def setup(M):
    (M / 'pf09_code').mkdir()
    for f in ('make_pf09.py', 'pf09_replication_analysis_cpu.ipynb', 'pf09b_brset_mbrset_10seeds_cpu.ipynb'): shutil.copy(H / f, M / 'pf09_code' / f)
    w = M / 'weights'; w.mkdir(); torch.manual_seed(0)
    torch.save({'model': timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, img_size=64).state_dict()}, w / 'RETFound_mae_natureCFP.pth')
def run(cells, M, dataset, mode='full'):
    ns = {'__name__': '__main__'}; buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for c in cells:
            c = c.replace("DATASET = 'odir'", f"DATASET = '{dataset}'").replace("MODE = 'full'", f"MODE = '{mode}'")
            c = c.replace("INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'", f"INP_ROOT = '{M}'; WORK = '{M}/out'")
            c = c.replace("BACKBONE = 'vit_large_patch16_224'", "BACKBONE = 'vit_tiny_patch16_224'\nBOOT = 200\nEPOCHS = 2")
            c = c.replace("timm.create_model(BACKBONE, pretrained=False, num_classes=0, global_pool='')", "timm.create_model(BACKBONE, pretrained=False, num_classes=0, global_pool='', img_size=64)")
            c = c.replace("transforms.Resize(256,", "transforms.Resize(72,").replace("transforms.CenterCrop(224)", "transforms.CenterCrop(64)")  # small images for a CPU test only
            c = c.replace("num_workers=4", "num_workers=0").replace("INP = '/kaggle/input'; OUT = '/kaggle/working/pf10c_combined.csv'", f"INP = '{M}'; OUT = '{M}/out/pf10c_combined.csv'")
            exec(c, ns)
    return buf.getvalue(), ns
P10 = code('pf10_finetune_gpu.ipynb')
rng = np.random.default_rng(3)
# ODIR-5K and DeepDRiD from the pf09 mock, with images; scenario with a person-level shift
M = pathlib.Path(tempfile.mkdtemp()); truth = m09['make'](M, 0.0, 1.5, 7); setup(M)
x = pd.read_excel(next(M.rglob('data.xlsx'))); td = M / 'datasets' / 'andrewmvd' / 'odir' / 'Training Images'; td.mkdir()
for _, r in x.iterrows():
    for side in ('Left', 'Right'):
        kw = str(r[f'{side}-Diagnostic Keywords']); img(td / r[f'{side}-Fundus'], float('retinopathy' in kw), rng)
for part, sub in (('training', 'regular-fundus-training'), ('validation', 'regular-fundus-validation')):
    t = pd.read_csv(next(M.rglob(f'regular-fundus-{part}.csv')))
    for _, r in t.iterrows():
        g = r.left_eye_DR_Level if '_l' in r.image_id else r.right_eye_DR_Level
        d = next(M.rglob(sub)) / 'Images' / str(r.patient_id); d.mkdir(parents=True, exist_ok=True); img(d / f'{r.image_id}.jpg', float(g > 0), rng)
ev = pd.read_excel(next(M.rglob('Challenge1_labels.xlsx')))
for _, r in ev.iterrows():
    d = next(M.rglob('Online-Challenge1&2-Evaluation')) / 'Images' / r.image_id.split('_')[0]; d.mkdir(parents=True, exist_ok=True); img(d / f'{r.image_id}.jpg', float(r.iloc[1] > 0), rng)
t0 = time.time(); out, ns = run(P10, M, 'odir', 'timing')
check(f'timing mode runs and computes no score ({time.time() - t0:.0f} s)', 'TIMING odir' in out and not (M / 'out' / 'pf10_outputs' / 'pf10_odir_results.csv').exists())
for d in ('odir', 'deepdrid'):
    t0 = time.time(); out, ns = run(P10, M, d)
    T = pd.read_csv(M / 'out' / 'pf10_outputs' / f'pf10_{d}_results.csv'); A = pd.read_csv(M / 'out' / 'pf10_outputs' / f'pf10_{d}_auroc.csv')
    g = T.set_index('quantity')
    check(f'{d}: ran ({time.time() - t0:.0f} s); six quantities; counts {g.loc["main", "clear_pairs"]}/{g.loc["main", "control_people"]} == {truth[d]}',
          set(T.quantity) == {'main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3'} and (int(g.loc['main', 'clear_pairs']), int(g.loc['main', 'control_people'])) == truth[d])
    check(f'{d}: parts add up', abs(g.loc['main', 'estimate'] - g.loc['C3-C2', 'estimate'] - g.loc['C2-C1', 'estimate']) < 2e-4 and abs(g.loc['C3', 'estimate'] - g.loc['C1', 'estimate'] - g.loc['main', 'estimate']) < 2e-4)
    check(f'{d}: the fine-tuned model learned the planted signal (eye-level AUROC {A.iloc[0, 1]:.3f} > 0.7)', A.iloc[0, 1] > 0.7)
(M / 'out' / 'pf10_outputs' / 'out').mkdir(); outc, nsc = run(code('pf10c_combine_cpu.ipynb'), M / 'out' / 'pf10_outputs', 'odir'); C = pd.read_csv(M / 'out' / 'pf10_outputs' / 'out' / 'pf10c_combined.csv')
Z = nsc['Z']; w = {n: float(Z[f'{n}__weight']) for n in ('odir', 'deepdrid')}
manual = sum(w[n] * float(Z[f'{n}__main__pt']) for n in w) / sum(w.values())
check('pf10c: combined new = pair-weighted mean; original datasets skipped when absent',
      abs(C.set_index('quantity').loc['main', 'estimate'] - round(manual, 4)) < 1e-9 and 'skipped' in outc)
# BRSET loaders (pf04 cells via pf09b) with images
MB = pathlib.Path(tempfile.mkdtemp()); m04['make'](MB, 0.0, 1.5, 7); setup(MB)
b = pd.read_csv(next(MB.rglob('labels_brset.csv'))); fp = next(MB.rglob('labels_brset.csv')).parent / 'fundus_photos'; fp.mkdir()
for _, r in b.iterrows(): img(fp / f'{r.image_id}.jpg', float(r.DR_ICDR > 0), rng)
t0 = time.time(); out, ns = run(P10, MB, 'brset')
T = pd.read_csv(MB / 'out' / 'pf10_outputs' / 'pf10_brset_results.csv'); A = pd.read_csv(MB / 'out' / 'pf10_outputs' / 'pf10_brset_auroc.csv')
check(f'brset: ran ({time.time() - t0:.0f} s); 150 clear pairs and 300 controls; AUROC {A.iloc[0, 1]:.3f} > 0.7',
      int(T.clear_pairs.iloc[0]) == 150 and int(T.control_people.iloc[0]) == 300 and A.iloc[0, 1] > 0.7)
print('\nALL PASS' if not fails else f'\n{len(fails)} FAILED: {fails}')
