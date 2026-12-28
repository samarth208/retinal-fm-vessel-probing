"""pf07: expected precision for protocol amendment 1 (replication in ODIR-5K and DeepDRiD). Same model as pf02:
concordance of diseased eyes against control eyes (comparison 3) minus concordance against the same person's
unaffected eye (comparison 1), per dataset and combined over the replication datasets weighted by clear pairs. Also the two parts, (3) minus (2) and
(2) minus (1), where (2) is against unaffected eyes of other clear-pair people.
Simulated scores only: no image, feature or label is read. Run with numpy and pandas."""
import numpy as np, pandas as pd, os
OUTCSV = os.environ.get('PF07_OUT', 'pf07_precision_simulation.csv')
from statistics import NormalDist
Z = NormalDist()

NP = {'ODIR': 437, 'DeepDRiD': 131}      # clear pairs (pf06; DeepDRiD with all graded photographs)
NC = {'ODIR': 2366, 'DeepDRiD': 161}     # control people, no retinopathy in either eye (pf06)
K = 5                                     # folds, grouped by person
SIMS, BOOT, SEED = 150, 1000, 2027
rng = np.random.default_rng(SEED)

def simulate(n, nc, rho, g, delta):
    """Scores: person effect (share rho of variance), plus g for people with retinopathy in either eye
    (recognition of the person or early disease), plus delta for the diseased eye."""
    s = np.sqrt(1 - rho)
    a = rng.normal(0, np.sqrt(rho), n)
    u = a + g + rng.normal(0, s, n)
    d = a + g + delta + rng.normal(0, s, n)
    ac = rng.normal(0, np.sqrt(rho), nc)
    c = np.stack([ac + rng.normal(0, s, nc), ac + rng.normal(0, s, nc)])   # both eyes of each control person
    fp, fc = np.arange(n) % K, np.arange(nc) % K
    w = (d > u).astype(float)
    S2 = (fp[:, None] == fp[None, :]) & ~np.eye(n, dtype=bool)
    M2 = ((d[:, None] > u[None, :]) & S2).astype(float)
    S3 = (fp[:, None] == fc[None, :]).astype(float)
    M3 = ((d[:, None] > c[0][None, :]).astype(float) + (d[:, None] > c[1][None, :])) * S3
    return w, M2, S2.astype(float), M3, 2 * S3

def concordances(Cp, Cc, w, M2, S2, M3, S3):
    """Cp, Cc: resampling counts (rows = resamples) for clear-pair people and control people."""
    c1 = (Cp * w).sum(1) / Cp.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        b2 = (Cp @ M2.T) / (Cp @ S2.T)
        b3 = (Cc @ M3.T) / (Cc @ S3.T)
    def avg(b):
        k = Cp * np.isfinite(b)
        return (k * np.nan_to_num(b)).sum(1) / k.sum(1)
    return c1, avg(b2), avg(b3)

rows = []
ntot = sum(NP.values())
for rho in (0.0, 0.3, 0.6):          # share of score variance shared by a person's two eyes
    for g in (0.0, 0.25):             # person-level shift in people with retinopathy, in score SD
        for c2_true in (0.65, 0.80): # true concordance against other clear-pair people
            delta = np.sqrt(2) * Z.inv_cdf(c2_true)
            t1 = Z.cdf(delta / np.sqrt(2 * (1 - rho))); t3 = Z.cdf((delta + g) / np.sqrt(2))
            res = {k: [] for k in ('main', 'p32', 'p21')}; half = {k: [] for k in res}; excl = 0; dh = {ds: [] for ds in NP}
            for _ in range(SIMS):
                pt = {k: 0.0 for k in res}; bt = {k: np.zeros(BOOT) for k in res}
                for ds in NP:
                    n, nc = NP[ds], NC[ds]; wgt = n / ntot
                    parts = simulate(n, nc, rho, g, delta)
                    c1, c2, c3 = concordances(np.ones((1, n)), np.ones((1, nc)), *parts)
                    Cp = rng.multinomial(n, np.full(n, 1 / n), size=BOOT).astype(float)
                    Cc = rng.multinomial(nc, np.full(nc, 1 / nc), size=BOOT).astype(float)
                    b1, b2, b3 = concordances(Cp, Cc, *parts)
                    lo_d, hi_d = np.percentile(b3 - b1, [2.5, 97.5]); dh[ds].append((hi_d - lo_d) / 2)
                    for k, p, b in (('main', c3 - c1, b3 - b1), ('p32', c3 - c2, b3 - b2), ('p21', c2 - c1, b2 - b1)):
                        pt[k] += wgt * p[0]; bt[k] += wgt * b
                for k in res:
                    lo, hi = np.percentile(bt[k], [2.5, 97.5])
                    res[k].append(pt[k]); half[k].append((hi - lo) / 2)
                    if k == 'main': excl += (lo > 0) or (hi < 0)
            rows.append({'rho': rho, 'g': g, 'C2_true': c2_true, 'C1_true': round(t1, 3), 'C3_true': round(t3, 3),
                         'main_true': round(t3 - t1, 3), 'main_mean_est': round(float(np.mean(res['main'])), 3),
                         'main_CI_halfwidth': round(float(np.median(half['main'])), 3),
                         'main_share_CI_excludes_0': round(excl / SIMS, 2),
                         **{f'main_CI_halfwidth_{ds}': round(float(np.median(dh[ds])), 3) for ds in NP},
                         'p32_true': round(t3 - c2_true, 3), 'p32_CI_halfwidth': round(float(np.median(half['p32'])), 3),
                         'p21_true': round(c2_true - t1, 3), 'p21_CI_halfwidth': round(float(np.median(half['p21'])), 3)})
R = pd.DataFrame(rows)
R.to_csv(OUTCSV, index=False)
print(R.to_string(index=False))
