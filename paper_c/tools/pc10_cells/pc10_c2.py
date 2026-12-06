# Cell 2 - identical AutoMorph result trees for the AutoMorph map and the manual mask; AutoMorph M3 (4 parallel workers)
from concurrent.futures import ProcessPoolExecutor
F['uid'] = F['uid'].astype(str)
ROWS = F[F.uid.isin(list(loc))].reset_index(drop=True); print('images with AutoMorph maps', len(ROWS), flush=True)
def manual_mask(r, shape):
    img = FP.imread(r.path); gt = np.array(Image.open(r.gt_path).convert('L')) > 127
    _, _, _, lab, *_ = FP.process_without_gb(img.copy(), (gt*255).astype(np.uint8), [], [], [])
    m = lab > 127
    if m.shape != shape: m = cv2.resize(m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m
def build(DATA, rows, kind):
    R = f'{DATA}/Results'; shutil.rmtree(DATA, ignore_errors=True)
    for d in ['M0', 'M2/binary_vessel/resize_binary', 'M2/optic_disc_cup/resized', 'M2/artery_vein/resized']: os.makedirs(f'{R}/{d}')
    CROP[CROP.Name.isin([u+'.png' for u in rows.uid])].to_csv(f'{R}/M0/crop_info.csv', index=False)
    blank = np.zeros((912, 912, 3), np.uint8); bad = []
    for r in rows.itertuples():
        try:
            c = loc[r.uid]; am = np.array(Image.open(f'{c}/M2/binary_vessel/raw_binary/{r.uid}.png').convert('L')) > 0
            m = am if kind == 'am' else manual_mask(r, am.shape)
            cv2.imwrite(f'{R}/M2/binary_vessel/resize_binary/{r.uid}.png', cv2.resize(m.astype(np.uint8)*255, (912, 912), interpolation=cv2.INTER_NEAREST))
            d = cv2.imread(f'{c}/M2/optic_disc_cup/raw/{r.uid}.png')
            cv2.imwrite(f'{R}/M2/optic_disc_cup/resized/{r.uid}.png', cv2.resize(d, (912, 912), interpolation=cv2.INTER_NEAREST))
            cv2.imwrite(f'{R}/M2/artery_vein/resized/{r.uid}.png', blank)
        except Exception as e: bad.append((r.uid, repr(e)[:120]))
    return bad
def regen(R):   # AutoMorph M2 code (filter_frag and the A/V equivalent), file loops wrapped
    bv = R+'/M2/binary_vessel/'; av = R+'/M2/artery_vein/'
    for p in [bv+'binary_process/', bv+'binary_skeleton/', av+'artery_binary_process/', av+'vein_binary_process/', av+'artery_binary_skeleton/', av+'vein_binary_skeleton/']: os.makedirs(p, exist_ok=True)
    for i in sorted(os.listdir(bv+'resize_binary')):
        img = io.imread(bv+'resize_binary/'+i, as_gray=True).astype(np.int64); img2 = remove_small_objects(img > 0, 30, connectivity=5)
        io.imsave(bv+'binary_process/'+i, 255*(img2.astype('uint8')), check_contrast=False)
        io.imsave(bv+'binary_skeleton/'+i, 255*(skeletonize(img2).astype('uint8')), check_contrast=False)
    for i in sorted(os.listdir(av+'resized')):
        img = cv2.resize(io.imread(av+'resized/'+i).astype(np.int64), (912, 912), interpolation=cv2.INTER_NEAREST) > 0
        img_r = remove_small_objects(img[..., 0] + img[..., 1], 30, connectivity=5); img_b = remove_small_objects(img[..., 2] + img[..., 1], 30, connectivity=5)
        for nm, x in [('artery', img_r), ('vein', img_b)]:
            io.imsave(f'{av}{nm}_binary_process/{i}', 255*(x.astype('uint8')), check_contrast=False)
            io.imsave(f'{av}{nm}_binary_skeleton/{i}', 255*(skeletonize(x).astype('uint8')), check_contrast=False)
def task(args):
    gi, kind, uids = args; DATA = f'{WORK}/m3c/{kind}_{gi}'; t = time.time(); rows = ROWS[ROWS.uid.isin(uids)]
    try:
        bad = build(DATA, rows, kind); R = DATA+'/Results'; regen(R)
        ns = dict(os=os, cv2=cv2, np=np, shutil=shutil, measure=measure, pd=pd, AUTOMORPH_DATA=DATA); exec(ODC_CODE, ns)
        ns['optic_disc_centre'](f'{R}/M2/optic_disc_cup/resized/', f'{R}/M2/binary_vessel/', f'{R}/M2/artery_vein/')
        nmac = len(os.listdir(f'{R}/M2/binary_vessel/macular_centred_binary_skeleton')); ndisc = len(os.listdir(f'{R}/M2/binary_vessel/disc_centred_binary_skeleton'))
        outs = []; rcs = []
        for d, s, cen, of in SCRIPTS:
            os.makedirs(f'{R}/M3/{cen}/Width', exist_ok=True)
            rc = subprocess.run([sys.executable, s], cwd=os.path.join(AM, d), env=dict(os.environ, AUTOMORPH_DATA=DATA), capture_output=True, text=True); rcs.append(rc.returncode)
            f = f'{R}/M3/{cen}/{of}'
            if os.path.exists(f): x = pd.read_csv(f); x['centre'] = cen; outs.append(x)
            elif (nmac if cen == 'Macular_centred' else ndisc) > 0: print(kind, gi, cen, 'rc', rc.returncode, rc.stderr[-300:], flush=True)
        o = pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()
        o['kind'] = kind; shutil.rmtree(DATA, ignore_errors=True)
        return o, {'group': gi, 'kind': kind, 'n': len(rows), 'macular': nmac, 'disc': ndisc, 'rc': rcs, 'rows_out': len(o), 'build_errors': len(bad), 'first_error': bad[0] if bad else '', 'min': round((time.time()-t)/60, 1)}
    except Exception: return pd.DataFrame(), {'group': gi, 'kind': kind, 'n': len(rows), 'error': traceback.format_exc()[-500:]}
NG = 4; groups = [list(ROWS.uid[i::NG]) for i in range(NG)]
TASKS = [(g, k, groups[g]) for g in range(NG) for k in ('am', 'man')]
os.makedirs(f'{WORK}/m3c', exist_ok=True); res = []
with ProcessPoolExecutor(4) as ex:
    for o, st in ex.map(task, TASKS): res.append(o); print(st, '| total', round((time.time()-T0)/60, 1), 'min', flush=True)
FE = pd.concat([r for r in res if len(r)], ignore_index=True); FE['uid'] = FE.Name.astype(str).str.replace('.png', '', regex=False)
FE.to_csv(OUT+'/fives_m3_features.csv', index=False)
for c in ['Vessel_density', 'Fractal_dimension', 'Average_width']: FE[c] = pd.to_numeric(FE[c], errors='coerce').replace(-1, np.nan)
print('M3 rows', len(FE), FE.groupby(['kind', 'centre']).size().to_dict(), '| non-missing VD', FE.groupby('kind').Vessel_density.apply(lambda s: int(s.notna().sum())).to_dict(), flush=True)
