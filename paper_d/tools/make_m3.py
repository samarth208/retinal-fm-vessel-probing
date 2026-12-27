"""Builds the CPU feature notebooks (AutoMorph M3) for the segmentation outputs. The M3 code is the one used in Paper 1 (PC05), unchanged."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
s = [''.join(c['source']) for c in json.load(open(ROOT.parent/'Paper_C/notebooks/pc05_fullB_features_shard0_cpu.ipynb'))['cells'] if c['cell_type'] == 'code']
PARTS = {'pd06_r1': ('pd02_outputs', 2), 'pd07_orig': ('seg_orig', 3), 'pd08_common': ('seg_common', 3), 'pd09_r6': ('seg_r6', 2)}
RUNS = {f'{n}_features_{k}_cpu': (d, k, m) for n, (d, m) in PARTS.items() for k in range(m)}
a = s[0].index('PC4 = sorted'); b = s[0].index('for d in CHUNKS: print(')
FIND = r'''def find(name):
    for root, dirs, _ in os.walk('/kaggle/input'):
        if name in dirs: return os.path.join(root, name)
        dirs[:] = [d for d in dirs if d != 'fundus_photos' and not d.startswith('chunk')]
    raise FileNotFoundError(name)
IN = find(STAGE); ALLCH = sorted(glob.glob(IN + '/chunk[0-9][0-9]')); CHUNKS = ALLCH[SHARD::NSHARD]
print('input', IN, '| chunks', len(ALLCH), '| this shard', [os.path.basename(d) for d in CHUNKS])
'''
c1 = s[0][:a] + FIND + s[0][b:]
g0 = c1.index("    r = subprocess.run(['git','clone'"); g1 = c1.index("print('AutoMorph commit'")
c1 = c1[:g0] + r'''    subprocess.run(['git', 'clone', '-q', '--filter=blob:none', '--no-checkout', 'https://github.com/rmaphoh/AutoMorph.git', AM], check=True)
    subprocess.run(['git', '-C', AM, 'sparse-checkout', 'set', '--no-cone', '/M3_feature_zone/', '/M3_feature_whole_pic/', '/M2_lwnet_disc_cup/generate_av_results.py'], check=True)
    subprocess.run(['git', '-C', AM, 'checkout', '-q', COMMIT], check=True)
assert subprocess.run(['git', '-C', AM, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() == COMMIT
''' + c1[g1:]
c1 = c1.replace('# Cell 1 - setup, locate PC04 outputs, AutoMorph M3 code (PB02d)\nSHARD, NSHARD = 0, 4\n', "# Setup, segmentation chunks and AutoMorph feature code\nSTAGE, SHARD, NSHARD = @RUN@\nCOMMIT = '9a953e5edfa419b454e9fb7b06235eb413828d05'\n").replace("OUT = '/kaggle/working/pc05_outputs'", "OUT = f'/kaggle/working/m3_{STAGE}_{SHARD}'")
c1 = c1.replace("LEAD = 'M2", "print('python', sys.version.split()[0], '| numpy', np.__version__, '| cv2', cv2.__version__)\nLEAD = 'M2")
c3 = s[2].replace('# Cell 3 - M3 over every PC01 chunk', '# Features for every chunk').replace("shutil.rmtree(AM, ignore_errors=True); print('M3 done", '''M = pd.read_csv(f'{OUT}/ALL_Macular_Features.csv'); cd = M.Name.map(lambda n: os.path.basename(str(n)).rsplit('.', 1)[0].split('__')[1])
print('rows', len(M), '| non-missing by size:'); print(M.groupby(cd)[['Vessel_density', 'Fractal_dimension', 'Average_width', 'Artery_Average_width', 'Vein_Average_width', 'CRAE_Knudtson_zone_b']].count().assign(rows=cd.value_counts()).to_string())
shutil.rmtree(AM, ignore_errors=True); print('M3 done''')
assert '@RUN@' in c1 and 'COMMIT' in c1 and 'm3_{STAGE}' in c1 and 'non-missing by size' in c3 and 'pc05' not in c1 + c3
code = lambda t: {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': t.splitlines(True)}
for name, run in RUNS.items():
    md = [f'# {name[:4]}: AutoMorph features for {run[0]}, part {run[1] + 1} of {run[2]} (CPU, internet on)\n', 'Prints counts only.']
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': md}] + [code(t) for t in (c1.replace('@RUN@', repr(run)[1:-1]), s[1], c3)],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (ROOT/'notebooks'/f'{name}.ipynb').write_text(json.dumps(nb, indent=1, ensure_ascii=False))
