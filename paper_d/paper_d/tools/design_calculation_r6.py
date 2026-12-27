"""Precision of the R6 main setting on invented data (no BRSET values).
Prints the 98.75% half-width of the bias, in percentage points per decade, for division by image size, size adjustment and common resolution."""
import numpy as np

def assign(age, share, gap, rng):
    """Pick the images that become low resolution, tilted towards young ages until the target age gap is reached."""
    k = int(round(share*len(age))); z = (age - age.mean())/age.std(); g = rng.gumbel(size=len(age)); lo, hi = 0, 40
    for _ in range(14):
        m = (lo + hi)/2; s = np.argsort(m*z - g)[:k]; mask = np.zeros(len(age), bool); mask[s] = True
        if age[~mask].mean() - age[mask].mean() < gap: lo = m
        else: hi = m
    return mask

def slope(a, g, y):
    a, y = a - a.mean(), y - y.mean()
    if g is None: return (a@y)/(a@a)
    g = g - g.mean(); return ((a@y)*(g@g) - (g@y)*(a@g))/((a@a)*(g@g) - (a@g)**2)

def spread(n, age_sd, shift, noise, mixtures, reps, seed, share=.10, gap=25):
    r = np.random.default_rng(seed); age = np.clip(r.normal(59.9, age_sd, n), 5, 95)
    full = 100 - .9*(age - 60)/10 + r.normal(0, 12, n); low = full*(1 + shift/100) + r.normal(0, noise, n); out = []
    for _ in range(reps):
        i = r.integers(0, n, n); a, f, l = age[i]/10, full[i], low[i]; ref = slope(a, None, f)/f.mean()*100; acc = np.zeros(2)
        for _ in range(mixtures):
            m = assign(a*10 + r.normal(0, 1e-6, n), share, gap, r); y = np.where(m, l, f)
            acc += [slope(a, None, y)/y.mean()*100 - ref, slope(a, m.astype(float), y)/y.mean()*100 - ref]
        out.append([*acc/mixtures, slope(a, None, l)/l.mean()*100 - ref])
    return np.array(out).std(0)

if __name__ == '__main__':
    for n, sd in ((700, 14), (1200, 14), (1000, 16.5)):
        for k in (1, 10):
            for shift, noise in ((0, 5), (-5, 8), (-15, 12)):
                print(n, 'patients | age SD', sd, '| mixtures', k, '| shift %', shift, '| noise', noise, '|', np.round(2.5*np.mean([spread(n, sd, shift, noise, k, 120, s) for s in range(4)], 0), 2), flush=True)
