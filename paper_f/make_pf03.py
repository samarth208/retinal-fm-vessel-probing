"""Builds pf03_mbrset_retfound_features_gpu.ipynb: RETFound features for mBRSET with the same weights and
preprocessing as the existing BRSET files. Run only after the Paper 4 protocol is posted. No classifier is fit."""
import json, pathlib
HERE = pathlib.Path(__file__).resolve().parent
C1 = r'''# Cell 1 - inputs: RETFound weights, mBRSET labels and images, BRSET files for the consistency check
import glob, os, pathlib, time
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working'); DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def find(pattern):
    hits = sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)); return hits[0] if hits else None
WEIGHTS = find('RETFound_mae_natureCFP.pth'); assert WEIGHTS, 'attach the RETFound weights'
labels = None
for p in sorted(glob.glob(INP + '/**/*.csv', recursive=True)):
    try: c = set(pd.read_csv(p, nrows=0).columns)
    except Exception: continue
    if {'patient', 'file', 'laterality', 'final_icdr'} <= c: labels = p; break
assert labels, 'attach mBRSET'
rel = pathlib.Path(labels).relative_to(INP).parts
root = pathlib.Path(INP, *rel[:3]) if rel[0] in ('datasets', 'notebooks') else pathlib.Path(INP, rel[0])
dirs = {}
for ext in ('jpg', 'jpeg', 'png'):
    for f in glob.glob(f'{root}/**/*.{ext}', recursive=True): dirs[os.path.dirname(f)] = dirs.get(os.path.dirname(f), 0) + 1
IMG_DIR = max(dirs.items(), key=lambda kv: kv[1])[0]
def path_of(fname):
    stem = os.path.splitext(str(fname))[0]
    for e in ('.jpg', '.jpeg', '.png'):
        p = os.path.join(IMG_DIR, stem + e)
        if os.path.exists(p): return p
    return None
m = pd.read_csv(labels)
paths = [path_of(f) for f in m.file]
order = pd.DataFrame({'file': [os.path.splitext(str(f))[0] for f, p in zip(m.file, paths) if p], 'abs_path': [p for p in paths if p]})
print('torch', torch.__version__, '| timm', timm.__version__, '| GPU', torch.cuda.is_available())
print('mBRSET label rows', len(m), '| photographs found', len(order))
'''
C2 = r'''# Cell 2 - the same preprocessing, backbone and feature as the BRSET RETFound files
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]; IMAGENET_STD = [0.229, 0.224, 0.225]
eval_tf_official = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
class PathDataset(Dataset):
    def __init__(self, paths, transform): self.paths = list(paths); self.tf = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert('RGB')), i
def build_retfound_backbone():
    m = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=0, global_pool='')
    raw = torch.load(WEIGHTS, map_location='cpu', weights_only=False)
    state = raw['model'] if isinstance(raw, dict) and 'model' in raw else raw
    missing, unexpected = m.load_state_dict(state, strict=False)
    print(f'RETFound backbone load: missing={len(missing)}, unexpected={len(unexpected)}')
    return m.to(DEVICE)
def run_feature_extraction(encoder, ds, batch=48, num_workers=4):
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats = np.zeros((len(ds), 1024), dtype=np.float32); idx = 0
    encoder.eval()
    with torch.no_grad():
        for x, i in loader:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                tokens = encoder.forward_features(x)
            f = tokens[:, 0]
            feats[idx:idx + f.size(0)] = f.float().cpu().numpy(); idx += f.size(0)
    return feats
encoder = build_retfound_backbone()
'''
C3 = r'''# Cell 3 - consistency check: re-encode 64 BRSET test photographs and compare with the stored features
bi, stored, bdir = find('brset_index.csv'), find('brset_test_retfound_official.npy'), None
for d in glob.glob(INP + '/**/fundus_photos', recursive=True): bdir = d; break
if bi and stored and bdir:
    test_ids = pd.read_csv(bi).query("split == 'test'").image_id.astype(str).tolist()[:64]
    again = run_feature_extraction(encoder, PathDataset([os.path.join(bdir, f'{i}.jpg') for i in test_ids], eval_tf_official))
    ref = np.load(stored, mmap_mode='r')[:64]
    cos = (again * ref).sum(1) / (np.linalg.norm(again, axis=1) * np.linalg.norm(ref, axis=1))
    print(f'BRSET consistency check, 64 photographs: max abs difference {np.abs(again - ref).max():.4f} | minimum cosine similarity {cos.min():.5f}')
    assert cos.min() > 0.999, 'the pipeline does not reproduce the stored BRSET features'
else:
    print('BRSET consistency check skipped: attach BRSET, brset-baseline and retfound-official-preproc-all-datasets')
'''
C4 = r'''# Cell 4 - extract and save mBRSET features, with the row order beside them
t0 = time.time()
feats = run_feature_extraction(encoder, PathDataset(order.abs_path, eval_tf_official))
ok = np.isfinite(feats).all(1) & (np.abs(feats).sum(1) > 0)
np.save(OUT / 'mbrset_retfound_official_v2.npy', feats)
order[['file']].to_csv(OUT / 'mbrset_retfound_official_v2_rows.csv', index=False)
print(f'mBRSET RETFound features {feats.shape} in {(time.time() - t0) / 60:.1f} min | unusable rows {int((~ok).sum())}')
assert ok.all()
'''
def cell(s): return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': s.splitlines(keepends=True)}
nb = {'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': ['# pf03: RETFound features for mBRSET\n', 'Same weights and preprocessing as the BRSET RETFound files. GPU, no internet. No classifier is fit. Keep this notebook private.']}] + [cell(c) for c in (C1, C2, C3, C4)],
      'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
for i, c in enumerate(nb['cells']): c['id'] = f'c{i}'
(HERE / 'pf03_mbrset_retfound_features_gpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
