# pf08: RETFound (primary) and DINOv2 (check) features for ODIR-5K and DeepDRiD, as in protocol amendment 1 (commit c50eb37).
# Same backbones, preprocessing and feature as pf03 and the earlier BRSET files. Each model must first reproduce stored BRSET
# features on 64 photographs (cosine similarity > 0.999). Internet off. No classifier is fit and no label is read here.
import glob, os, pathlib, time
import numpy as np, pandas as pd, torch, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
INP = '/kaggle/input'; OUT = pathlib.Path('/kaggle/working'); DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
def find(pattern):
    hits = sorted(glob.glob(f'{INP}/**/{pattern}', recursive=True)); return hits[0] if hits else None
WEIGHTS = find('RETFound_mae_natureCFP.pth'); assert WEIGHTS, 'attach the RETFound weights'
HUBCONF = find('facebookresearch_dinov2_main/hubconf.py'); assert HUBCONF, 'attach the pf08c output'
# ODIR-5K original training images (one per eye); DeepDRiD regular fundus photographs (pf08a output)
dirs = {}
for f in glob.glob(INP + '/**/Training Images/*.jpg', recursive=True): dirs[os.path.dirname(f)] = dirs.get(os.path.dirname(f), 0) + 1
ODIR_DIR = max(dirs.items(), key=lambda kv: kv[1])[0]
odir = sorted(os.listdir(ODIR_DIR)); odir = [f for f in odir if f.lower().endswith('.jpg')]
ddr = sorted(glob.glob(INP + '/**/regular_fundus_images/**/*.jpg', recursive=True))
ddr_root = ddr[0].split('/regular_fundus_images/')[0] + '/regular_fundus_images/'
sets = {'odir': (pd.DataFrame({'file': odir}), [os.path.join(ODIR_DIR, f) for f in odir]),
        'deepdrid': (pd.DataFrame({'file': [p.replace(ddr_root, '') for p in ddr]}), ddr)}
print('torch', torch.__version__, '| timm', timm.__version__, '| GPU', torch.cuda.is_available())
print('ODIR-5K photographs', len(odir), '| DeepDRiD photographs', len(ddr))
IMAGENET_MEAN = [0.485, 0.456, 0.406]; IMAGENET_STD = [0.229, 0.224, 0.225]
eval_tf_official = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
class PathDataset(Dataset):
    def __init__(self, paths, transform): self.paths = list(paths); self.tf = transform
    def __len__(self): return len(self.paths)
    def __getitem__(self, i): return self.tf(Image.open(self.paths[i]).convert('RGB')), i
def run_feature_extraction(fn, ds, batch=48, num_workers=4):
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=num_workers, pin_memory=True)
    feats = np.zeros((len(ds), 1024), dtype=np.float32); idx = 0
    with torch.no_grad():
        for x, i in loader:
            x = x.to(DEVICE, non_blocking=True)
            with torch.amp.autocast('cuda', enabled=torch.cuda.is_available()):
                f = fn(x)
            feats[idx:idx + f.size(0)] = f.float().cpu().numpy(); idx += f.size(0)
    return feats
bi = find('brset_index.csv'); bdir = next(iter(glob.glob(INP + '/**/fundus_photos', recursive=True)), None)
def check(fn, stored_name, split, label):
    stored = find(stored_name); assert bi and bdir and stored, f'attach BRSET, brset-baseline and the file {stored_name}'
    ids = pd.read_csv(bi).query("split == @split").image_id.astype(str).tolist()[:64]
    again = run_feature_extraction(fn, PathDataset([os.path.join(bdir, f'{i}.jpg') for i in ids], eval_tf_official))
    ref = np.load(stored, mmap_mode='r')[:64]
    cos = (again * ref).sum(1) / (np.linalg.norm(again, axis=1) * np.linalg.norm(ref, axis=1))
    print(f'{label} BRSET consistency check, 64 {split} photographs: max abs difference {np.abs(again - ref).max():.4f} | minimum cosine similarity {cos.min():.5f}')
    assert cos.min() > 0.999, f'{label}: the pipeline does not reproduce the stored BRSET features'
def extract_all(fn, tag):
    for name, (rows, paths) in sets.items():
        t0 = time.time(); feats = run_feature_extraction(fn, PathDataset(paths, eval_tf_official))
        ok = np.isfinite(feats).all(1) & (np.abs(feats).sum(1) > 0)
        np.save(OUT / f'{name}_{tag}_pf08.npy', feats); rows.to_csv(OUT / f'{name}_{tag}_pf08_rows.csv', index=False)
        print(f'{name} {tag} features {feats.shape} in {(time.time() - t0) / 60:.1f} min | unusable rows {int((~ok).sum())}')
        assert ok.all()
# RETFound (primary): the pf03 backbone
m = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=0, global_pool='')
raw = torch.load(WEIGHTS, map_location='cpu', weights_only=False)
missing, unexpected = m.load_state_dict(raw['model'] if isinstance(raw, dict) and 'model' in raw else raw, strict=False)
print(f'RETFound backbone load: missing={len(missing)}, unexpected={len(unexpected)}')
m = m.to(DEVICE).eval(); retfound = lambda x: m.forward_features(x)[:, 0]
check(retfound, 'brset_test_retfound_official.npy', 'test', 'RETFound')
extract_all(retfound, 'retfound'); del m; torch.cuda.empty_cache()
# DINOv2 ViT-L/14 (check): the same hub model as the earlier DINOv2 files, loaded from the pf08c copy
torch.hub.set_dir(os.path.dirname(os.path.dirname(HUBCONF)))
d = torch.hub.load(os.path.dirname(HUBCONF), 'dinov2_vitl14', source='local').to(DEVICE).eval()
dino = lambda x: d(x)
check(dino, 'brset_train_dinov2_official.npy', 'train', 'DINOv2')
extract_all(dino, 'dinov2')
print('pf08 done')
