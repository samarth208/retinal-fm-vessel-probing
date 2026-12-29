"""Builds the fine-tuned check F1 of protocol amendment 2 for Messidor-2 (amendment 3).
pf13_finetune_messidor2_gpu.ipynb: the pf10 fine-tuning cells, unchanged apart from the Messidor-2 loader (cells 1 to 5 of the posted
pf12 analysis notebook) and the Messidor-2 photograph paths. Fold seed 2027, training seed 2027, the same settings as the other datasets.
pf13c_combine_cpu.ipynb: F1 combined over ODIR-5K, DeepDRiD and Messidor-2 from the saved aggregates, weighted by clear pairs."""
import ast, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
PF10 = {n.targets[0].id: n.value.value for n in ast.parse((HERE / 'make_pf10.py').read_text()).body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ('G1', 'G2', 'G3', 'G4', 'C_COMB')}

def swap(text, old, new):
    assert text.count(old) == 1, f'expected one match for: {old[:60]}'
    return text.replace(old, new)

H1 = r'''# Cell 1 - run settings, posted code, Messidor-2 loader (unchanged) and comparison functions (unchanged)
DATASET = 'messidor2'
MODE = 'full'             # 'timing' (no held-out score) or 'full'
import glob, hashlib, json, os, pathlib, time
INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'
POSTED = {'pf12_messidor2_analysis_cpu.ipynb': '0204a1bd3da9414a'}
CODE = os.path.dirname(sorted(glob.glob(INP_ROOT + '/**/pf12_code/make_pf12.py', recursive=True))[0])
for f, h in POSTED.items():
    got = hashlib.sha256(open(f'{CODE}/{f}', 'rb').read()).hexdigest(); print(f, got[:16]); assert got.startswith(h), f
cells = [''.join(c['source']) for c in json.load(open(f'{CODE}/pf12_messidor2_analysis_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
for c in cells[:5]:   # settings, loader, people and folds, (frozen classifier, unused), comparisons; run unchanged
    exec(c.replace("'/kaggle/input'", repr(INP_ROOT)).replace("'/kaggle/working/", repr(WORK + '/')[:-1]), globals())
'''
tail = PF10['G1'][PF10['G1'].index("OUT = pathlib.Path(WORK + '/pf10_outputs')"):]
H1 += tail

H2 = swap(PF10['G2'], 'def image_paths(name, keys):\n', '''def image_paths(name, keys):
    if name == 'messidor2':
        files = [f for f in glob.glob(INP + '/**/messidor2/**/*', recursive=True) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        m = {os.path.splitext(os.path.basename(f))[0].lower(): f for f in files}
        return keys.map(m.get)
''')

C13 = swap(PF10['C_COMB'], "OUT = '/kaggle/working/pf10c_combined.csv'", "OUT = '/kaggle/working/pf13c_combined.csv'")
C13 = swap(C13, "for label, names in (('combined new', ('odir', 'deepdrid')), ('combined original', ('brset', 'mbrset'))):",
           "for label, names in (('combined new (three datasets)', ('odir', 'deepdrid', 'messidor2')),):")
C13 = C13.replace('# pf10c - combine the saved F1 aggregates (amendment 2): ODIR-5K and DeepDRiD; BRSET and mBRSET.',
                  '# pf13c - combine the saved F1 aggregates (amendments 2 and 3): ODIR-5K, DeepDRiD and Messidor-2.')

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
def write(fname, title, cells):
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [title]}] + [cell(c) for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
    (HERE / fname).write_text(json.dumps(nb, indent=1))
if __name__ == '__main__':
    write('pf13_finetune_messidor2_gpu.ipynb', '# pf13: fine-tuned check F1 for Messidor-2 (amendments 2 and 3)\nGPU, no internet. Aggregates only. Keep private.',
          [H1, H2, PF10['G3'], PF10['G4']])
    write('pf13c_combine_cpu.ipynb', '# pf13c: F1 combined over the three new datasets (amendments 2 and 3)\nReads saved aggregates only.', [C13])
    print('written')
