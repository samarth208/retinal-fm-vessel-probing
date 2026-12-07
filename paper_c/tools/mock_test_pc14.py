"""Mock test of PC14 on synthetic FIVES-like data (structure as PC10/PC03 outputs). Asserts on real logged values are turned into
recorded checks (they cannot hold on synthetic data); the mock checks parsing, M1 stem matching (full paths), tertile counts and the figure."""
import json, pathlib, shutil, sys
import numpy as np, pandas as pd
ROOT = pathlib.Path(sys.argv[1])
nb = json.load(open(ROOT/'notebooks'/'pc14_fig5_fives_cpu.ipynb')); cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
M = pathlib.Path('/tmp/mock_pc14'); shutil.rmtree(M, ignore_errors=True); rng = np.random.default_rng(0)
cat = np.array(list('ADGN'))[np.arange(800) % 4]; uid = [f'tr_{i}_{c}' for i, c in enumerate(cat)]
rps = np.where(cat == 'G', 30, np.where(cat == 'N', 25, 14)) + rng.normal(0, 8, 800)
man = 0.076 + rng.normal(0, 0.01, 800); am = man - 0.02 - 0.0001*(rps - 20) + rng.normal(0, 0.004, 800); am[:4] = np.nan
D = pd.DataFrame({'category': cat, 'rps': rps, 'L': 40 - 0.5*rps, 'proj_E': rng.normal(-2.5, .5, 800), 'Vessel_density_am': am, 'Vessel_density_man': man}, index=pd.Index(uid, name='uid'))
D['err_vessel_density'] = D.Vessel_density_am - D.Vessel_density_man; D['mean_vessel_density'] = (D.Vessel_density_am + D.Vessel_density_man)/2
(M/'in'/'pc10'/'pc10_outputs').mkdir(parents=True); D.to_csv(M/'in'/'pc10'/'pc10_outputs'/'fives_c_per_image.csv')
pr = np.where(rng.random(800) < np.where(cat == 'G', 0.4, 0.08) + 0.004*(rps - 20).clip(0), 2, rng.choice([0, 1], 800))
ch = M/'in'/'pc03'/'pc03_outputs'/'chunk00'; ch.mkdir(parents=True)
pd.DataFrame({'Name': [f'/kaggle/working/am/images/{u}.png' for u in uid], 'Prediction': pr}).to_csv(ch/'results_ensemble.csv', index=False)
pd.DataFrame({'Name': [f'{u}.png' for u in uid], 'radius': 1000}).to_csv(ch/'crop_info.csv', index=False)
g = {'__name__': '__main__'}
for c in cells:
    c = c.replace("INP = '/kaggle/input'", f"INP = '{M}/in'").replace("pathlib.Path('/kaggle/working/pc14_outputs')", f"pathlib.Path('{M}/out')")
    c = c.replace('range(2000)', 'range(200)')
    c = '\n'.join(('_chk = (' + l.strip()[len('assert '):] + ')') if l.strip().startswith('assert ') else l for l in c.split('\n'))
    c = c.replace('; assert got == v, ', '; _chk = (got == v, ')
    c = c.replace("('PC11 counts not reproduced', c, got, v)", "('PC11 counts not reproduced', c, got, v))")
    exec(c, g)
print('\nMOCK CHECKS: images with M1', len(g['D']), '(expect 800) | rejects', int(g['D'].reject.sum()), '| truth', int((pr == 2).sum()),
      '| BA n', g['BA']['n'], '(expect 796) | figure', (M/'out'/'fig5_experiment_C.png').exists())
