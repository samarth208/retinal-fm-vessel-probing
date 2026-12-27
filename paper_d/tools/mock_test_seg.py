"""Mock test of pd03, pd04 and pd05 with synthetic images and a stub AutoMorph."""
import io, json, pathlib, shutil, tempfile
import pandas as pd
from PIL import Image
ROOT = pathlib.Path(__file__).resolve().parents[1]
STUB = (ROOT/'tools'/'mock_test_pd02.py').read_text().split('STUB = """')[1].split('"""')[0]
for name in ('pd03_heldout_orig_gpu', 'pd04_heldout_common_gpu', 'pd05_r6_copies_gpu'):
    cells = [''.join(c['source']) for c in json.load(open(ROOT/'notebooks'/f'{name}.ipynb'))['cells'] if c['cell_type'] == 'code']
    M = pathlib.Path(tempfile.mkdtemp()); P = M/'in/b/fundus_photos'; P.mkdir(parents=True); fz = M/'in/k/pd01_outputs'; fz.mkdir(parents=True); (M/'work').mkdir()
    grp = ['Canon 2984x2304' if i % 3 else 'Canon 951x874' for i in range(250)]; ids = [f'img{i:05d}' for i in range(330)]
    for i, d in enumerate(ids): Image.new('RGB', (298, 230) if i >= 250 or i % 3 else (95, 87), (120, 60, 20)).save(P/f'{d}.jpg', quality=90)
    pd.DataFrame({'image_id': ids[:250], 'grp': grp}).to_csv(fz/'heldout.csv', index=False)
    pd.DataFrame({'image_id': ids[1:250:3] + ids[250:], 'set': ['heldout']*83 + ['paper1']*80}).to_csv(fz/'r6_set.csv', index=False)
    json.dump({'S880': .305, 'S18': .18, 'groups': [{'grp': 'Canon 2984x2304', 'crop': 2882.}, {'grp': 'Canon 951x874', 'crop': 916.}]}, open(fz/'freeze.json', 'w'))
    for g in (0, 1): d = M/f'work/AM_gpu{g}'; d.mkdir(); (d/'stub.py').write_text(STUB); (d/'run.sh').write_text('python3 stub.py\n'); (d/'generate_resolution.py').write_text('')
    ns = {}
    for k, c in enumerate(cells):
        c = c.replace("INP = '/kaggle/input'", f"INP = '{M}/in'").replace("'/kaggle/working'", f"'{M}/work'").replace('STAGGER = 20', 'STAGGER = 0')
        if k == 1: ns['WORKERS'] = [(g, M/f'work/AM_gpu{g}') for g in (0, 1)]; ns['src'] = M/'work/none'; continue
        exec(c, ns)
    Q, mk = ns['Q'], ns['make_copy']; size = lambda i, c: Image.open(io.BytesIO(mk(ids[i], c))).size
    assert Q[['vessel', 'artery', 'vein', 'disc']].all().all()
    if ns['JOB'] == 'orig': assert len(Q) == 250 and mk(ids[1], 'orig') == (P/f'{ids[1]}.jpg').read_bytes()
    if ns['JOB'] == 'common': assert len(Q) == 250 and size(1, 'common') == (round(298*880/2882), round(230*880/2882)) and size(0, 'common') == (round(95*880/916), round(87*880/916))
    if ns['JOB'] == 'r6': assert len(Q) == 83 + 160 and size(251, 's880') == (round(.305*298), round(.305*230)) and size(1, 's18') == (round(.18*298), round(.18*230))
    shutil.rmtree(M, ignore_errors=True)
print('MOCK TEST PASSED: pd03, pd04, pd05')
