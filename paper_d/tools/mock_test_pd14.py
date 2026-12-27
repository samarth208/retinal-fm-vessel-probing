"""Runs pd14 on synthetic eyes with segmentation replaced by the drawn vessels, so the answers are known. argv: AutoMorph checkout, empty work folder."""
import sys, os, io, json, pathlib, numpy as np, cv2, pandas as pd, time
from PIL import Image
am, W = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve(); sys.path.insert(0, str(pathlib.Path(__file__).parent)); import make_pd14 as mk
D = W/'input/x/Fundus-AVSeg'; (D/'images').mkdir(parents=True); (D/'annotation').mkdir(); N = 6; rng = np.random.default_rng(1)
for n in range(N):
    w, h, r = ((2656, 1992, 1100) if n % 2 else (1280, 1280, 630)); c = (w//2 + 7, h//2 - 4); q = r/1100; img = np.zeros((h, w, 3), np.uint8); lab = img.copy(); cv2.circle(img, c, r, (190, 110, 60), -1)
    for j in range(14):
        a, b = rng.uniform(0, 6.28, 2); p = [(int(c[0] + .8*r*np.cos(t)), int(c[1] + .8*r*np.sin(t))) for t in (a, b)]; t = max(1, int(rng.integers(8, 26)*q)); m = np.zeros((h, w), np.uint8); cv2.line(m, *p, 1, t); m = m > 0
        old = lab.any(-1); col = (255, 0, 0) if j % 2 else (0, 0, 255); lab[m & ~old] = col; lab[m & old & (lab != col).any(-1)] = (0, 255, 0)
    lab[(lab == 0).all(-1) & (cv2.circle(np.zeros((h, w), np.uint8), (c[0] - r//2, c[1]), 12, 1, -1) > 0)] = 255
    img[lab.any(-1)] = (110, 30, 20); Image.fromarray(img).save(D/f'images/{n+1}_N.png'); Image.fromarray(lab).save(D/f'annotation/{n+1}_N.png')
work = W/'working'; work.mkdir(); fix = lambda s: s.replace("'/kaggle/input'", repr(str(W/'input'))).replace("'/kaggle/working'", repr(str(work))).replace("'/tmp/feat'", repr(str(W/'feat'))).replace('len(IDS) == 100', f'len(IDS) == {N}').replace('j + 50', 'j + 6').replace('j//50', 'j//6').replace('len(ITEMS), 50', 'len(ITEMS), 6').replace("NP = 4", "NP = 2")
g = {}; exec(fix(mk.C1), g); g['src'] = am; exec(fix(mk.C3), g)
ITEMS = [(i, c) for c in g['CONDS'] for i in g['IDS']]; g['TASKS'] = [(ITEMS[j:j + 6], g['OUT']/f'chunk{j//6:02d}') for j in range(0, len(ITEMS), 6)]; exec(fix(mk.C5), g)
sh = {}  # fake segmentation: the drawn vessels, eroded or shifted by nothing, through each copy's own crop
for part, f in g['TASKS']:
    rows = []
    for d in ('M0', 'M1', 'M2/binary_vessel/resize_binary', 'M2/artery_vein/resized'): (f/d).mkdir(parents=True, exist_ok=True)
    for i, c in part:
        R = g['REF'][i, c]; k = g['GEO'][i, c]['crop']; s = f'{i}__{c}'; rows.append({'Name': s + '.png', 'centre_w': 0, 'centre_h': 0, 'radius': k//2, 'Scale': k/912, 'Scale_resolution': 8*k/912})
        Image.fromarray(((R > 0)*255).astype(np.uint8)).save(f/f'M2/binary_vessel/resize_binary/{s}.png'); Image.fromarray(np.stack([R == 1, R == 3, R == 2], -1).astype(np.uint8)*255).save(f/f'M2/artery_vein/resized/{s}.png')
    pd.DataFrame(rows).to_csv(f/'M0/crop_info.csv', index=False); pd.DataFrame({'Name': [r['Name'] for r in rows], 'Prediction': 0}).to_csv(f/'M1/results_ensemble.csv', index=False)
t = time.time(); exec(fix(mk.C6), g); print('feature seconds', round(time.time() - t, 1), 'for', len(g['F']))
F = g['F'].set_index(['image', 'cond']); K = ['Vessel_density', 'Fractal_dimension', 'arteriolar_width', 'venular_width']; a, b = F.xs('manual', level='cond')[K].astype(float), F.xs('orig', level='cond')[K].astype(float)
assert np.allclose(a, b.loc[a.index]), 'manual and identical segmentation must agree'; z = pd.read_csv(g['OUT']/'dice.csv'); print(z.groupby('cond')[['dice_artery', 'dice_vein', 'dice_vessel']].mean().round(4)); assert z.dice_vessel.min() > .99
for c in ('s880', 's521'): d = (F.xs(c, level='cond')[K].astype(float).loc[a.index]/a - 1).abs().max(); print(c, 'largest relative change of the same drawing seen through the crop of the copy', d.round(4).to_dict()); assert d.max() < .06
# the reference mapping must equal a plain crop and nearest-neighbour resize of the label
i = g['IDS'][1]; L, _ = g['classes'](i); e = g['GEO'][i, 'orig']; c, p = e['cut'], e['pad']; sq = np.zeros((e['side'],)*2, np.uint8); sq[p[0]:p[1], p[2]:p[3]] = L[c[0]:c[1], c[2]:c[3]]
assert np.array_equal(np.array(Image.fromarray(sq).resize((912, 912), Image.NEAREST)), g['REF'][i, 'orig']); print('ALL CHECKS PASSED')
