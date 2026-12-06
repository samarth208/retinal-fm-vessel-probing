"""Figure: experiment G transfer-adjusted sensitivity analysis (post hoc). Parses results/pc09_v1/pc09_v1_log_clean.txt only."""
import re, pathlib
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
L = [re.sub(r'^[\d.]+s\t\d+\t', '', l) for l in open(ROOT/'results/pc09_v1/pc09_v1_log_clean.txt').read().splitlines()]
i = next(k for k, l in enumerate(L) if l.startswith('grid (age'))
G = {}
for l in L[i+2:]:
    p = l.split()
    if len(p) != 9 or p[0] not in ('arteriolar_width', 'venular_width'): break
    G.setdefault((p[0], p[1]), []).append(tuple(map(float, p[2:6])))
lam = {}
j = next(k for k, l in enumerate(L) if l.startswith('===== empirical'))
for l in L[j+2:j+7]:
    p = l.split()
    lam[p[0]] = (float(p[2]), float(p[3]), float(p[4]))
raw = {}
for l in L:
    m = re.match(r'\s*(arteriolar_width|venular_width)\s+(age10|nikon)\s+no correction\s+NaN\s+([-\d.]+)', l)
    if m: raw[(m.group(1), m.group(2))] = float(m.group(3))
fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True)
lab = {'arteriolar_width': 'Arteriolar width', 'venular_width': 'Venular width'}
cov = {'age10': 'Age (px per 10 years)', 'nikon': 'Camera: Nikon vs Canon (px)'}
for r, cv in enumerate(['age10', 'nikon']):
    for c, k in enumerate(['arteriolar_width', 'venular_width']):
        ax = axes[r, c]; d = G[(k, cv)]; x = [t[0] for t in d]
        ax.fill_between(x, [t[2] for t in d], [t[3] for t in d], color='#9ecae1', alpha=0.6, lw=0, label='95% CI')
        ax.plot(x, [t[1] for t in d], color='#08519c', lw=2, label='Bias-adjusted coefficient')
        e, lo, hi = lam[k]; ax.axvspan(lo, hi, color='#fdae6b', alpha=0.35, lw=0, label=f'Empirical transfer {e:.2f} [{lo:.2f}, {hi:.2f}]')
        ax.axvline(e, color='#d94801', lw=1.2, ls='--')
        ax.axhline(0, color='k', lw=0.8)
        ax.axhline(raw[(k, cv)], color='grey', lw=1.2, ls=':', label=f'No correction ({raw[(k, cv)]:.2f})')
        ax.plot([1.0], [d[-1][1]], 'o', color='#a50f15', ms=6, label='Full transfer (pre-registered)')
        ax.set_title(f'{lab[k]}: {cov[cv]}', fontsize=10)
        if r == 1: ax.set_xlabel('Assumed lightness transfer, λ (hue correction fixed)')
        if c == 0: ax.set_ylabel('Coefficient')
        ax.legend(fontsize=7, loc='best', frameon=False)
fig.suptitle('Experiment G: sensitivity of clinical associations to the assumed transfer of lightness sensitivity (post hoc)', fontsize=10.5)
fig.tight_layout(); out = ROOT/'figures'/'fig_g_transfer.png'; fig.savefig(out, dpi=200); print('saved', out, {kk: len(v) for kk, v in G.items()}, lam)
