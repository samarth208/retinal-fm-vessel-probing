"""Builds the fine-tuned check F1 of protocol amendment 2.
pf10_finetune_gpu.ipynb: one dataset per run (DATASET), RETFound with the last 4 blocks, final norm and a linear head trained,
fold seed 2027, scores for held-out folds only, then the unchanged pf04 comparisons and bootstrap. MODE 'timing' measures
training speed on one fold and computes no held-out score.
pf10c_combine_cpu.ipynb: combines the saved F1 aggregates (new datasets; original datasets).
Loaders and comparison functions come from the posted notebooks (pf09 for ODIR-5K and DeepDRiD, pf09b = pf04 cells 1 to 5 for
BRSET and mBRSET), executed unchanged after a SHA-256 check. Prints and saves aggregates only."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent

G1 = r'''# Cell 1 - run settings, posted code, loaders (unchanged) and comparison functions (unchanged)
DATASET = 'odir'          # one of 'odir', 'deepdrid', 'brset', 'mbrset'
MODE = 'full'             # 'timing' (no held-out score) or 'full'
import glob, hashlib, json, os, pathlib, time
INP_ROOT = '/kaggle/input'; WORK = '/kaggle/working'
POSTED = {'pf09_replication_analysis_cpu.ipynb': '7f4c62165aeb6e5c', 'pf09b_brset_mbrset_10seeds_cpu.ipynb': '926a5c011bbce10b'}
CODE = os.path.dirname(sorted(glob.glob(INP_ROOT + '/**/pf09_code/make_pf09.py', recursive=True))[0])
for f, h in POSTED.items():
    got = hashlib.sha256(open(f'{CODE}/{f}', 'rb').read()).hexdigest(); print(f, got[:16]); assert got.startswith(h), f
src = 'pf09_replication_analysis_cpu.ipynb' if DATASET in ('odir', 'deepdrid') else 'pf09b_brset_mbrset_10seeds_cpu.ipynb'
cells = [''.join(c['source']) for c in json.load(open(f'{CODE}/{src}'))['cells'] if c['cell_type'] == 'code']
for c in cells[:5]:   # settings, loaders, people and folds, (frozen classifier, unused), comparisons; run unchanged (the paths are the same on Kaggle)
    exec(c.replace("'/kaggle/input'", repr(INP_ROOT)).replace("'/kaggle/working/", repr(WORK + '/')[:-1]), globals())
OUT = pathlib.Path(WORK + '/pf10_outputs'); OUT.mkdir(parents=True, exist_ok=True)
FOLD_SEED, TRAIN_SEED, EPOCHS, WARMUP, BATCH = 2027, 2027, 10, 1, 32
LR_BLOCKS, LR_HEAD, WD, N_TRAIN_BLOCKS = 1e-4, 1e-3, 0.05, 4
BACKBONE = 'vit_large_patch16_224'
'''

G2 = r'''# Cell 2 - photograph paths
def image_paths(name, keys):
    if name == 'odir':
        d = {}
        for f in glob.glob(INP + '/**/Training Images/*.jpg', recursive=True): d[os.path.dirname(f)] = d.get(os.path.dirname(f), 0) + 1
        root = max(d.items(), key=lambda kv: kv[1])[0]
        return keys.map(lambda k: os.path.join(root, k + '.jpg'))
    if name == 'deepdrid':
        files = glob.glob(INP + '/**/regular_fundus_images/**/*.jpg', recursive=True)
        m = {f.split('/regular_fundus_images/')[1].split('/')[0] + '|' + os.path.splitext(os.path.basename(f))[0]: f for f in files}
        return keys.map(m.get)
    if name == 'brset':
        root = sorted(glob.glob(INP + '/**/fundus_photos', recursive=True))[0]
        return keys.map(lambda k: os.path.join(root, k + '.jpg'))
    rel = pathlib.Path(LABELS['mbrset']).relative_to(INP).parts
    root = pathlib.Path(INP, *rel[:3]) if rel[0] in ('datasets', 'notebooks') else pathlib.Path(INP, rel[0])
    d = {}
    for ext in ('jpg', 'jpeg', 'png'):
        for f in glob.glob(f'{root}/**/*.{ext}', recursive=True): d[os.path.dirname(f)] = d.get(os.path.dirname(f), 0) + 1
    img_dir = max(d.items(), key=lambda kv: kv[1])[0]
    def one(k):
        for e in ('.jpg', '.jpeg', '.png'):
            p = os.path.join(img_dir, k + e)
            if os.path.exists(p): return p
        return None
    return keys.map(one)
x, e, p = build(IMG[DATASET], True)
p = p[p.n_eyes >= 1]
fold = assign_folds(p, FOLD_SEED)
x['path'] = image_paths(DATASET, x.key)
assert x.path.notna().all() and x.path.map(os.path.exists).all(), f'{int((~x.path.map(lambda q: bool(q) and os.path.exists(q))).sum())} photographs not found'
x['fold'] = x.person.map(fold).values; x['y'] = (x.grade > 0).astype(int)
print(f'{DATASET}: photographs {len(x)}, people {x.person.nunique()}, clear pairs {S(int((p.type == "clear").sum()))}, control people {S(int((p.type == "control").sum()))}')
'''

G3 = r'''# Cell 3 - partial fine-tuning of RETFound (amendment 2, section 4); held-out folds are used only for their scores
import torch, timm, numpy as np
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
base = [transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224)]
tf_train = transforms.Compose(base + [transforms.RandomHorizontalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.1, contrast=0.1),
                                      transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
tf_eval = transforms.Compose(base + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
class Photos(Dataset):
    def __init__(self, paths, y, tf): self.p, self.y, self.tf = list(paths), np.asarray(y, np.float32), tf
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.tf(Image.open(self.p[i]).convert('RGB')), self.y[i]
WEIGHTS = find('RETFound_mae_natureCFP.pth'); assert WEIGHTS, 'attach the RETFound weights'
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        m = timm.create_model(BACKBONE, pretrained=False, num_classes=0, global_pool='')
        raw = torch.load(WEIGHTS, map_location='cpu', weights_only=False)
        missing, unexpected = m.load_state_dict(raw['model'] if isinstance(raw, dict) and 'model' in raw else raw, strict=False)
        assert not [k for k in missing if not k.startswith('head')], f'missing backbone weights: {missing[:5]}'
        for q in m.parameters(): q.requires_grad = False
        self.frozen_blocks, self.train_blocks = m.blocks[:-N_TRAIN_BLOCKS], m.blocks[-N_TRAIN_BLOCKS:]
        for q in list(self.train_blocks.parameters()) + list(m.norm.parameters()): q.requires_grad = True
        self.m, self.head = m, nn.Linear(m.embed_dim, 1)
    def forward(self, img):
        m = self.m
        with torch.no_grad():
            h = m.norm_pre(m._pos_embed(m.patch_embed(img)))
            h = self.frozen_blocks(h)
        h = m.norm(self.train_blocks(h))
        return self.head(h[:, 0]).squeeze(1)
def train_fold(tr, max_steps=None):
    torch.manual_seed(TRAIN_SEED); np.random.seed(TRAIN_SEED)
    net = Net().to(DEVICE)
    groups = [{'params': list(net.train_blocks.parameters()) + list(net.m.norm.parameters()), 'lr': LR_BLOCKS}, {'params': net.head.parameters(), 'lr': LR_HEAD}]
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    dl = DataLoader(Photos(tr.path, tr.y, tf_train), batch_size=BATCH, shuffle=True, num_workers=4, drop_last=False, pin_memory=True)
    total, warm = EPOCHS * len(dl), WARMUP * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda', enabled=DEVICE.type == 'cuda'); lossf = nn.BCEWithLogitsLoss(); step, t0 = 0, time.time()
    net.train()
    for ep in range(EPOCHS):
        for img, y in dl:
            img, y = img.to(DEVICE, non_blocking=True), y.to(DEVICE)
            with torch.amp.autocast('cuda', enabled=DEVICE.type == 'cuda'):
                loss = lossf(net(img), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); step += 1
            if max_steps and step >= max_steps: return net, (time.time() - t0) / step, len(dl)
        print(f'  epoch {ep + 1}/{EPOCHS}: last batch loss {loss.item():.3f} | {(time.time() - t0) / 60:.1f} min')
    return net, (time.time() - t0) / step, len(dl)
@torch.no_grad()
def score(net, te):
    net.eval(); out = []
    for img, _ in DataLoader(Photos(te.path, te.y, tf_eval), batch_size=64, shuffle=False, num_workers=4):
        with torch.amp.autocast('cuda', enabled=DEVICE.type == 'cuda'):
            out.append(net(img.to(DEVICE)).float().cpu().numpy())
    return np.concatenate(out)
print('torch', torch.__version__, '| timm', timm.__version__, '| device', DEVICE, '| trainable parameters',
      sum(q.numel() for q in Net().parameters() if q.requires_grad))
'''

G4 = r'''# Cell 4 - timing run (no held-out score) or the full F1 run
if MODE == 'timing':
    tr = x[x.fold != 0]
    _, sec, nb = train_fold(tr, max_steps=40)
    print(f'TIMING {DATASET}: {sec:.2f} s per step, {nb} steps per epoch, estimated {sec * nb * EPOCHS * K / 3600:.2f} h for {K} folds x {EPOCHS} epochs (scoring not included)')
else:
    t0 = time.time(); s = np.full(len(x), np.nan)
    for k in range(K):
        tr, te = x[x.fold != k], x[x.fold == k]
        assert not set(tr.person) & set(te.person), 'a person is in both training and held-out photographs'
        net, sec, nb = train_fold(tr)
        s[te.index.values] = score(net, te); del net; torch.cuda.empty_cache()
        print(f'fold {k}: trained on {len(tr)} photographs, scored {len(te)} | {(time.time() - t0) / 60:.1f} min')
    assert np.isfinite(s).all()
    es = eye_scores(x, s, 'mean')
    MAT1 = matrices(p, e, es, fold); RES1 = estimate(MAT1)
    report('F1 fine-tuned RETFound (fold seed 2027)', DATASET, *RES1, MAT1['n'], MAT1['nc'])
    ee = es.rename('score').reset_index().merge(e[['person', 'eye', 'grade']], on=['person', 'eye'])
    ee['fold'] = ee.person.map(fold); ee = ee[ee.fold.notna()]
    aucs = [roc_auc_score(g.grade > 0, g.score) for _, g in ee.groupby('fold') if (g.grade > 0).nunique() == 2]
    T = pd.DataFrame(ROWS); T.to_csv(OUT / f'pf10_{DATASET}_results.csv', index=False)
    pd.DataFrame([{'dataset': DATASET, 'eye_level_auroc_mean_over_folds': round(float(np.mean(aucs)), 4), 'eyes': S(len(ee))}]).to_csv(OUT / f'pf10_{DATASET}_auroc.csv', index=False)
    np.savez(OUT / f'pf10_{DATASET}_bootstrap.npz', **{f'{DATASET}__{q}__pt': RES1[0][q] for q in QUANT}, **{f'{DATASET}__{q}__bt': RES1[1][q] for q in QUANT},
             **{f'{DATASET}__weight': MAT1['n'], f'{DATASET}__controls': MAT1['nc']})
    with pd.option_context('display.width', 200): print(T.to_string(index=False))
    print(f'eye-level AUROC (mean over folds): {np.mean(aucs):.4f} | total {(time.time() - t0) / 60:.1f} min. Aggregates only.')
'''

C_COMB = r'''# pf10c - combine the saved F1 aggregates (amendment 2): ODIR-5K and DeepDRiD; BRSET and mBRSET. Weighted by clear pairs.
import glob, numpy as np, pandas as pd
INP = '/kaggle/input'; OUT = '/kaggle/working/pf10c_combined.csv'; MASK = 10; S = lambda n: f'<{MASK}' if 0 < n < MASK else str(int(n))
QUANT = ('main', 'C3-C2', 'C2-C1', 'C1', 'C2', 'C3')
Z = {}
for f in sorted(glob.glob(INP + '/**/pf10_*_bootstrap.npz', recursive=True)): Z.update(dict(np.load(f)))
have = sorted({k.split('__')[0] for k in Z}); print('datasets:', have)
rows = []
for label, names in (('combined new', ('odir', 'deepdrid')), ('combined original', ('brset', 'mbrset'))):
    if not all(n in have for n in names): print('not all of', names, 'available; skipped'); continue
    W = {n: float(Z[f'{n}__weight']) for n in names}; TW = sum(W.values())
    for q in QUANT:
        pt = sum(W[n] * float(Z[f'{n}__{q}__pt']) for n in names) / TW
        bt = sum(W[n] * Z[f'{n}__{q}__bt'] for n in names) / TW
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        rows.append({'analysis': 'F1 fine-tuned RETFound (fold seed 2027)', 'dataset': label, 'quantity': q, 'estimate': round(pt, 4), 'ci_low': round(float(lo), 4),
                     'ci_high': round(float(hi), 4), 'clear_pairs': S(TW), 'control_people': S(sum(float(Z[f'{n}__controls']) for n in names))})
T = pd.DataFrame(rows); T.to_csv(OUT, index=False); print(T.to_string(index=False))
'''

def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
def write(fname, title, cells):
    nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [title]}] + [cell(c) for c in cells],
          'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
    (HERE / fname).write_text(json.dumps(nb, indent=1))
if __name__ == '__main__':
    write('pf10_finetune_gpu.ipynb', '# pf10: fine-tuned check F1 (amendment 2)\nGPU, no internet. One dataset per run. Aggregates only. Keep private.', [G1, G2, G3, G4])
    write('pf10c_combine_cpu.ipynb', '# pf10c: combine F1 aggregates (amendment 2)\nReads saved aggregates only.', [C_COMB])
    print('written')
