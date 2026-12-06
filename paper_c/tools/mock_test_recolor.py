import numpy as np, io, sys, time
from PIL import Image
sys.path.insert(0, '.')
import recolor as R
rng = np.random.default_rng(0); N = 512
yy, xx = np.mgrid[:N, :N]; r = np.hypot(yy - N/2, xx - N/2); fov = r < N*0.46
base = np.array([0.30, 0.10, 0.035])
lin = np.zeros((N, N, 3)) + base * (1 - 0.3*(r/N))[..., None]
ves = np.zeros((N, N), bool)
for k in range(6):
    ang = k*np.pi/6; d = np.abs((xx-N/2)*np.sin(ang) - (yy-N/2)*np.cos(ang)); ves |= (d < 2+k%3) & fov
lin[ves] *= np.array([0.55, 0.35, 0.45]); disc = (np.hypot(yy-N/2, xx-N*0.75) < 25); lin[disc] = [0.8, 0.6, 0.4]
a_true, b_true = np.array([2e-3, 2e-3, 2e-3]), np.array([1e-6, 1e-6, 1e-6])
noisy = lin + rng.standard_normal(lin.shape)*np.sqrt(a_true*lin + b_true); noisy[~fov] = 0
u8 = R.linear_to_srgb_u8(noisy)
res = {}
# 1 round trip
res['roundtrip_maxdiff'] = int(np.abs(R.linear_to_srgb_u8(R.srgb_to_linear(u8)).astype(int) - u8).max())
L0 = R.srgb_to_linear(u8)
# 2 noise estimate
a, b = R.estimate_noise(L0, fov & ~ves & ~disc); res['a_est'] = a.round(5).tolist(); res['b_est'] = b.round(7).tolist()
# 3 melanin monotone in Lab
bg = R.background_mask(u8, ves, disc)
labs = [R.median_lab(R.render(L0, R.t_melanin(d)), bg) for d in (0, .05, .1, .2)]
res['lab_by_d0'] = np.round(labs, 2).tolist()
res['L_monotone_down'] = bool(np.all(np.diff([l[0] for l in labs]) < 0))
# 4 gain-only and hue-only luminance matching (background, per image)
tM = R.t_melanin(0.2); Y0 = R.luminance(L0[bg]).mean(); YM = R.luminance((L0*tM)[bg]).mean(); g = YM/Y0
res['G3_lum_ratio_to_M3'] = round(float(R.luminance((L0*g)[bg]).mean()/YM), 6)
res['H3_lum_ratio_to_P0'] = round(float(R.luminance((L0*(tM/g))[bg]).mean()/Y0), 6)
res['H3_T'] = (tM/g).round(3).tolist(); res['M3_T'] = tM.round(3).tolist(); res['lens_T_s1'] = R.t_lens(1).round(3).tolist()
# 5 noise formula on a flat field
flat = np.full((400, 400, 3), 0.2); t = np.array([0.5, 0.7, 0.9])
z = R.noise_field(flat, t, a_true, b_true, seed=5)
res['noise_var_ratio'] = (z.var((0, 1)) / (a_true*0.2*t*(1-t) + b_true*(1-t**2))).round(3).tolist()
res['same_seed_same_field'] = bool(np.array_equal(z, R.noise_field(flat, t, a_true, b_true, seed=5)))
# 6 RPS fit + jpeg
ab = np.array([R.median_lab(R.render(L0, R.t_melanin(d)), bg)[1:] for d in np.linspace(0, .3, 12)])
rps = R.RPS().fit(ab); s = rps(ab); res['rps_monotone'] = bool(np.all(np.diff(s) > 0) or np.all(np.diff(s) < 0))
t0 = time.time(); jb = R.jpeg_bytes(R.render(L0, tM)); res['jpeg_kB'] = round(len(jb)/1024, 1); res['jpeg_s'] = round(time.time()-t0, 3)
dec = np.array(Image.open(io.BytesIO(jb))); res['jpeg_mean_abs_err'] = round(float(np.abs(dec.astype(int) - R.render(L0, tM).astype(int)).mean()), 3)
for k, v in res.items(): print(k, v)
