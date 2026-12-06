"""Mock test of PC06 (cells 1-2) on synthetic features with known effects: binary targets unchanged under EG/EH (expect robust),
A/V widths shifted by 3 m_rep under EG and E10 (expect sensitive), dose response 1/2/3 x for E05/E10/E15 on A/V; some reject-graded copies."""
import json, sys, pathlib, tempfile, numpy as np, pandas as pd
ROOT = pathlib.Path(sys.argv[1]); nb = json.load(open(ROOT/'notebooks/pc06_fullB_analysis_cpu.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); inp = tmp/'input'; PC1 = inp/'pc01/pc01_outputs'; P2 = inp/'pc02/pc02_outputs'; P5 = [inp/f'pc05s{i}/pc05_outputs' for i in range(4)]
for p in [PC1, P2] + P5: p.mkdir(parents=True)
rng = np.random.default_rng(2)
cols = {'Vessel_density': (0.08, 0.01), 'Fractal_dimension': (1.45, 0.03), 'Average_width': (15, 1.0), 'Artery_Average_width': (14, 1.2), 'Vein_Average_width': (17, 1.4),
        'Artery_Distance_tortuosity': (3, 0.5), 'Vein_Distance_tortuosity': (3, 0.5), 'Artery_Fractal_dimension': (1.3, 0.03), 'Vein_Fractal_dimension': (1.3, 0.03), 'CRAE_Knudtson_zone_b': (90, 8), 'CRVE_Knudtson_zone_b': (130, 10)}
keys = dict(zip(cols, ['vessel_density','fractal_dimension','mean_width','arteriolar_width','venular_width','arteriolar_tortuosity','venular_tortuosity','arteriolar_fd','venular_fd','crae','crve']))
json.dump({keys[c]: {'m_rep': s*0.05, 'sd_between': s, 'm_bio': 0.2*s, 'bounds': [m-5*s, m+5*s], 'n_diffs': 400} for c, (m, s) in cols.items()}, open(PC1/'margins.json', 'w'))
ids = [f'img{i:05d}' for i in range(300)]; pd.DataFrame({'image_id': ids, 'patient_id': [i//2 for i in range(300)], 'camera': 'Canon'}).to_csv(PC1/'b_sample.csv', index=False)
pd.DataFrame({'stage': ['full0'], 'sec': [100.0], 'n_inputs': [10]}).to_csv(PC1/'status.csv', index=False)
base = {c: rng.normal(m, s, 300) for c, (m, s) in cols.items()}
shift = {'EG': 3, 'E05': 1, 'E10': 2, 'E15': 3}
def rows(conds, idx):
    out = []
    for i in idx:
        for c in conds:
            r = {'Name': f'{ids[i]}__{c}.png'}
            for col, (m, s) in cols.items():
                v = base[col][i] + (0 if c == 'P0' else rng.normal(0, s*0.02))
                if col in ('Artery_Average_width', 'Vein_Average_width'): v += shift.get(c, 0)*s*0.05*1.5
                r[col] = v
            out.append(r)
    return pd.DataFrame(out)
a2 = pd.concat([rows(['P0'], range(300)), rows(['M3', 'E'], range(50))]); a2.to_csv(P2/'ALL_Macular_Features.csv', index=False)
pd.DataFrame({'Name': a2.Name, 'Prediction': 0}).to_csv(P2/'ALL_results_ensemble.csv', index=False)
CONDS = ['E05','E10','E15','EG','EH','NE','LY','MR']
for k, p in enumerate(P5):
    f = rows(CONDS, range(k*75, (k+1)*75)); f.to_csv(p/'ALL_Macular_Features.csv', index=False)
    pd.DataFrame({'Name': f.Name, 'Prediction': [2 if j % 37 == 0 else 0 for j in range(len(f))]}).to_csv(p/'ALL_results_ensemble.csv', index=False)
    pd.DataFrame({'chunk': [f'f{k}_chunk00'], 'rows': [len(f)]}).to_csv(p/'chunk_status.csv', index=False)
s1 = src[0].replace("'/kaggle/input/**/", f"'{inp}/**/").replace("OUT = '/kaggle/working/pc06_outputs'", f"OUT = r'{tmp}/pc06_outputs'")
ns = {}; exec(s1, ns); exec(src[1], ns)
T = pd.read_csv(tmp/'pc06_outputs/fullB_contrasts.csv').set_index(['contrast','target'])
exp = {('K2 gain only (EG)','vessel_density'): 'robust', ('K3 hue only (EH)','mean_width'): 'robust', ('K2 gain only (EG)','arteriolar_width'): 'sensitive', ('K1 pigmentation (E10)','venular_width'): 'sensitive', ('K4 noise only (NE)','venular_width'): 'robust'}
for k, v in exp.items(): print('CHECK', k, T.loc[k, 'class_m_rep'], '==', v, '->', T.loc[k, 'class_m_rep'] == v)
print('QC file exists:', (tmp/'pc06_outputs/fullB_contrasts_qc.csv').exists())
