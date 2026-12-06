import numpy as np, io, sys
from PIL import Image
sys.path.insert(0, "/sessions/lucid-modest-fermat/mnt/Samarth Research Work/Paper_C/tools"); import recolor as R
from scipy.ndimage import uniform_filter
def synth(S, rng, a, b, base):
    yy, xx = np.mgrid[:S, :S]; r = np.hypot(yy-S/2, xx-S/2); fov = r < S*0.46
    lin = np.zeros((S, S, 3)) + base*(1-0.3*(r/S))[..., None]
    for k in range(6):
        ang = k*np.pi/6; d = np.abs((xx-S/2)*np.sin(ang)-(yy-S/2)*np.cos(ang)); lin[(d < 2+k%3) & fov] *= [0.55,0.35,0.45]
    lin = lin + rng.standard_normal(lin.shape)*np.sqrt(a*lin+b); lin[~fov] = 0
    return lin, fov
def est_resid(lins, fovs, P=8, q=0.10):
    MS, VS = [[],[],[]], [[],[],[]]
    for lin, fov in zip(lins, fovs):
        sm = uniform_filter(lin, size=(3,3,1)); res = (lin - sm)*np.sqrt(9/8)
        H, W, _ = lin.shape; h, w = H//P*P, W//P*P
        f = lambda A: A[:h,:w].reshape(h//P,P,w//P,P,-1).transpose(0,2,1,3,4).reshape(-1,P*P,A.shape[-1])
        Lp, Rp = f(lin), f(res); Fp = f(fov[...,None].astype(float))[...,0].all(1)
        # flatness = variance of the 8x8 block of the smoothed image (structure), lowest decile
        Sp = f(uniform_filter(lin, size=(5,5,1))); flat = Sp.var(1).mean(1)
        keep = Fp & (flat <= np.quantile(flat[Fp], q))
        for c in range(3): MS[c].append(Lp[keep,:,c].mean(1)); VS[c].append(Rp[keep,:,c].var(1))
    out = []
    for c in range(3):
        m, v = np.concatenate(MS[c]), np.concatenate(VS[c]); co,*_ = np.linalg.lstsq(np.vstack([m,np.ones_like(m)]).T, v, rcond=None); out.append(co)
    return np.array(out)
rng = np.random.default_rng(0); a, b = 2e-3, 1e-6
for jpeg in (False, True):
    lins, fovs = [], []
    for i in range(20):
        base = np.array([0.30,0.10,0.035])*np.exp(rng.normal(0,0.4,3))
        lin, fov = synth(600, rng, a, b, base)
        if jpeg:
            u8 = R.linear_to_srgb_u8(lin); buf = io.BytesIO(); Image.fromarray(u8).save(buf, format='JPEG', quality=95); lin = R.srgb_to_linear(np.array(Image.open(buf)))
        else: lin = R.srgb_to_linear(R.linear_to_srgb_u8(lin))
        lins.append(lin); fovs.append(fov)
    co = est_resid(lins, fovs); print('jpeg', jpeg, 'a est', co[:,0].round(5), 'b est', co[:,1].round(7), '| true a', a, 'b', b)
