"""Mock test of PC14 v3 on synthetic FIVES-like data (structure as PC10/PC03/PC01 outputs and the FIVES folders). Asserts on real logged
values (and the real example-image id) are turned into recorded checks; the mock checks parsing, M1 stem matching, the adjusted-model
lines, tertile counts, the zoom rule and that both figures are written."""
import json, pathlib, shutil, sys, types
import numpy as np, pandas as pd, cv2
from PIL import Image
ROOT = pathlib.Path(sys.argv[1])
nb = json.load(open(ROOT/'notebooks'/'pc14_fig5_fives_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc14'); shutil.rmtree(M, ignore_errors=True); rng = np.random.default_rng(0)
cat = np.array(list('ADGN'))[np.arange(800) % 4]; uid = [f'tr_{i}_{c}' for i, c in enumerate(cat)]
rps = np.where(cat == 'G', 30, np.where(cat == 'N', 25, 14)) + rng.normal(0, 8, 800)
man = 0.076 + rng.normal(0, 0.01, 800); am = man - 0.02 - 0.0001*(rps - 20) + rng.normal(0, 0.004, 800); am[:4] = np.nan
D = pd.DataFrame({'category': cat, 'rps': rps, 'L': 40 - 0.5*rps, 'proj_E': rng.normal(-2.5, .5, 800), 'Vessel_density_am': am, 'Vessel_density_man': man,
                  'dice': rng.uniform(.6, .9, 800), 'sens': rng.uniform(.5, .8, 800)}, index=pd.Index(uid, name='uid'))
D['err_vessel_density'] = D.Vessel_density_am - D.Vessel_density_man; D['mean_vessel_density'] = (D.Vessel_density_am + D.Vessel_density_man)/2
(M/'in'/'pc10'/'pc10_outputs').mkdir(parents=True); D.to_csv(M/'in'/'pc10'/'pc10_outputs'/'fives_c_per_image.csv')
pr = np.where(rng.random(800) < np.where(cat == 'G', 0.4, 0.08) + 0.004*(rps - 20).clip(0), 2, rng.choice([0, 1], 800))
P3 = M/'in'/'pc03'/'pc03_outputs'; ch = P3/'chunk00'; (ch/'M2'/'binary_vessel'/'raw_binary').mkdir(parents=True)
pd.DataFrame({'Name': [f'/kaggle/working/am/images/{u}.png' for u in uid], 'Prediction': pr}).to_csv(ch/'results_ensemble.csv', index=False)
pd.DataFrame({'Name': [f'{u}.png' for u in uid], 'radius': 1000}).to_csv(ch/'crop_info.csv', index=False)
P1 = M/'in'/'pc01'/'pc01_outputs'; P1.mkdir(parents=True); json.dump({'E_logT': [-0.7324, -0.3186, 0.6757]}, open(P1/'calibration.json', 'w'))
FD = M/'in'/'fives'/'train'; (FD/'Original').mkdir(parents=True); (FD/'Ground truth').mkdir(parents=True); files = []
yy, xx = np.mgrid[:300, :300]; fovm = (yy-150)**2 + (xx-150)**2 < 140**2
for i, u in enumerate(uid):
    if cat[i] != 'N': continue
    im = np.zeros((300, 300, 3), np.uint8); im[fovm] = (170, 80, 40); gt = np.zeros((300, 300), np.uint8); cv2.line(gt, (40, 150), (260, 150), 255, 6); cv2.line(gt, (150, 40), (150, 260), 255, 3)
    im[gt > 0] = (120, 40, 20); Image.fromarray(im).save(FD/'Original'/f'{i}_N.png'); Image.fromarray(gt).save(FD/'Ground truth'/f'{i}_N.png')
    a_ = gt.copy(); a_[:, 148:153] = 0; Image.fromarray(a_).save(ch/'M2'/'binary_vessel'/'raw_binary'/f'{u}.png')
    files.append({'path': str(FD/'Original'/f'{i}_N.png'), 'file': f'{i}_N.png', 'uid': u, 'category': 'N', 'gt_path': str(FD/'Ground truth'/f'{i}_N.png')})
pd.DataFrame(files).to_csv(P3/'fives_files.csv', index=False)
fp = types.ModuleType('fundus_prep'); fp.imread = lambda p: np.array(Image.open(p).convert('RGB'))
fp.process_without_gb = lambda img, lab, *a: (img, None, None, lab, None); sys.modules['fundus_prep'] = fp
g = {'__name__': '__main__'}
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}/in'").replace("pathlib.Path('/kaggle/working/pc14_outputs')", f"pathlib.Path('{M}/out')")
    c = c.replace("pathlib.Path('/kaggle/working/tmp')", f"pathlib.Path('{M}/tmp')").replace('FP = get_fp()', 'import fundus_prep as FP').replace('range(2000)', 'range(200)')
    c = '\n'.join(('_chk = (' + l.strip()[len('assert '):] + ')') if l.strip().startswith('assert ') and 'beta[1] - b_rps' not in l else l for l in c.split('\n'))
    c = c.replace('; assert got == v, ', '; _chk = (got == v, ').replace("('PC11 counts not reproduced', c, got, v)", "('PC11 counts not reproduced', c, got, v))")
    exec(c, g)
out = sorted(p.name for p in (M/'out').iterdir())
print('\nMOCK CHECKS: images with M1', len(g['D']), '(expect 800) | rejects', int(g['D'].reject.sum()), '| truth', int((pr == 2).sum()), '| BA n', g['BA']['n'],
      '(expect 796) | example uid', g['uid'], '| zoom missed pixels', int(g['best']), 'of', int(g['miss'].sum()), '| outputs', out)
