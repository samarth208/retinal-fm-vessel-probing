"""Mock test of PC10b on the PC10 mock outputs (/tmp/mock_pc10), with M1 names written as full paths (the real format)."""
import json, pathlib, shutil, pandas as pd
ROOT = pathlib.Path(__file__).resolve().parents[1]; M = pathlib.Path('/tmp/mock_pc10')
src = ''.join(json.load(open(ROOT/'notebooks'/'pc10b_c_m1_fix_cpu.ipynb'))['cells'][1]['source'])
q = M/'input/pc03-fives-gpu/pc03_outputs/chunk00/results_ensemble.csv'; d = pd.read_csv(q)
d['Name'] = '/kaggle/working/AM0/Results/M0/images/' + d.Name.str.replace('/kaggle/working/AM0/Results/M0/images/', '', regex=False); d.to_csv(q, index=False)
p10 = M/'input/pc10/pc10_outputs'; p10.mkdir(parents=True, exist_ok=True); shutil.copy(M/'work/pc10_outputs/fives_c_per_image.csv', p10/'fives_c_per_image.csv')
src = src.replace("INP = '/kaggle/input'", f"INP = '{M}/input'").replace("OUT = '/kaggle/working/pc10b_outputs'", "OUT = '/tmp/mock_pc10b_out'")
exec(src, globals()); print('CHECK: matched', int(D.m1.notna().sum()), 'of', len(D), '| rejects', int((D.m1 == 2).sum()), '| n after exclusion', N)
