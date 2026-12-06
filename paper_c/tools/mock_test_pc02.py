"""Mock test of PC02 cell 4 (analysis) on synthetic features with known effects:
binary targets unchanged under G3/H3 (expect robust), A/V widths shifted by 3 m_rep under G3 and M3 (expect sensitive; H-AV true; H-mel true)."""
import json, sys, pathlib, tempfile, numpy as np, pandas as pd
ROOT = pathlib.Path(sys.argv[1]); nb = json.load(open(ROOT/'notebooks/pc02_pilot_features_analysis_cpu.ipynb'))
src = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
tmp = pathlib.Path(tempfile.mkdtemp()); PC1 = tmp/'pc01_outputs'; OUT = tmp/'pc02_outputs'; PC1.mkdir(); OUT.mkdir()
rng = np.random.default_rng(1)
cols = {'Vessel_density': (0.08, 0.01), 'Fractal_dimension': (1.45, 0.03), 'Average_width': (15, 1.0), 'Artery_Average_width': (14, 1.2), 'Vein_Average_width': (17, 1.4),
        'Artery_Distance_tortuosity': (3, 0.5), 'Vein_Distance_tortuosity': (3, 0.5), 'Artery_Fractal_dimension': (1.3, 0.03), 'Vein_Fractal_dimension': (1.3, 0.03), 'CRAE_Knudtson_zone_b': (90, 8), 'CRVE_Knudtson_zone_b': (130, 10)}
keys = {'Vessel_density':'vessel_density','Fractal_dimension':'fractal_dimension','Average_width':'mean_width','Artery_Average_width':'arteriolar_width','Vein_Average_width':'venular_width',
        'Artery_Distance_tortuosity':'arteriolar_tortuosity','Vein_Distance_tortuosity':'venular_tortuosity','Artery_Fractal_dimension':'arteriolar_fd','Vein_Fractal_dimension':'venular_fd','CRAE_Knudtson_zone_b':'crae','CRVE_Knudtson_zone_b':'crve'}
MARG = {keys[c]: {'m_rep': s*0.05, 'sd_between': s, 'm_bio': 0.2*s, 'bounds': [m-5*s, m+5*s], 'n_diffs': 400} for c, (m, s) in cols.items()}
json.dump(MARG, open(PC1/'margins.json', 'w'))
ids = [f'img{i:05d}' for i in range(300)]; pd.DataFrame({'image_id': ids, 'patient_id': [i//2 for i in range(300)], 'camera': 'Canon'}).to_csv(PC1/'b_sample.csv', index=False)
rows = []; base = {c: rng.normal(m, s, 300) for c, (m, s) in cols.items()}
for i, iid in enumerate(ids):
    conds = ['P0'] + (['M1','M2','M3','LY','G3','H3','N3','E'] if i < 50 else [])
    for c in conds:
        r = {'Name': f'{iid}__{c}.png'}
        for col, (m, s) in cols.items():
            v = base[col][i] + rng.normal(0, s*0.02)
            if col in ('Artery_Average_width', 'Vein_Average_width') and c in ('G3', 'M3'): v += 3*s*0.05
            r[col] = v
        rows.append(r)
F = pd.DataFrame(rows); F.loc[3, 'Vessel_density'] = 99.0   # one implausible value -> bounds
F.to_csv(OUT/'ALL_Macular_Features.csv', index=False)
pd.DataFrame({'Name': F.Name, 'Prediction': [0 if j % 7 else 1 for j in range(len(F))]}).to_csv(OUT/'ALL_results_ensemble.csv', index=False)
pd.DataFrame({'stage': ['stage1','stage1','stage2'], 'sec': [1800, 1850, 1200], 'n_inputs': [150, 150, 96]}).to_csv(PC1/'status.csv', index=False)
ns = {}
exec("import os, sys, glob, json, time, shutil, traceback\nimport numpy as np, pandas as pd\nT0=time.time()", ns); ns['OUT'] = str(OUT); ns['PC1'] = str(PC1)
exec(src[3], ns)
T = pd.read_csv(OUT/'pilot_contrasts.csv').set_index(['contrast','target'])
exp = {('K2 gain only (G3)','vessel_density'): 'robust', ('K3 hue only (H3)','mean_width'): 'robust', ('K2 gain only (G3)','arteriolar_width'): 'sensitive', ('K1 melanin (M3)','venular_width'): 'sensitive', ('K4 noise only (N3)','venular_width'): 'robust'}
for k, v in exp.items(): print('CHECK', k, T.loc[k, 'class_m_rep'], '==', v, '->', T.loc[k, 'class_m_rep'] == v)
