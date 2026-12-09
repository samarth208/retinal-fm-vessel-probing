"""Paper C, Figures 3 and 4 (version 3: second figure review; style unchanged), drawn only from logged outputs (no image or per-image data).

Style (agreed): Okabe-Ito colours for categories; DejaVu Sans; 17.0 cm wide; text >= 8 pt at final size; bold lowercase
panel letters with a short identifier; PNG at 600 dpi plus vector PDF; units named on every axis.
Sources (all in paper_c/results):
  Figure 3: pc06_v1/pc06_v1_log_clean.txt, PRIMARY block (pre-registered experiment B, plausibility bounds applied).
  Figure 4 top row: pc09_v1/pc09_v1_log_clean.txt (all 2,425 originals).
  Figure 4 bottom row: pc13_v1/pc13_v1_extract_for_figures.txt (lines copied verbatim from pc13_v1_log_clean.txt,
                       SHA-256 70a5a5b12d822ef6; the extract keeps the original line numbers).
Every plotted value is written with its source line to figures/figures_3_4_values.txt.
Usage: python make_figures_3_4.py <paper_c_root>
"""
import re, sys, pathlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.')
RES, OUT = ROOT/'results', ROOT/'figures'
OUT.mkdir(exist_ok=True)
STRIP = lambda l: re.sub(r'^\s*[\d.]+s\t\d+\t', '', l.rstrip('\n'))
OI = dict(blue='#0072B2', orange='#E69F00', green='#009E73', verm='#D55E00', purple='#CC79A7', sky='#56B4E9', grey='#7F7F7F', black='#000000')
W = 17.0/2.54  # 17.0 cm
FS = 8         # minimum font size at final size
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'axes.titlesize': FS, 'axes.labelsize': FS,
                     'xtick.labelsize': FS, 'ytick.labelsize': FS, 'legend.fontsize': FS, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'savefig.dpi': 600, 'pdf.fonttype': 42,
                     'mathtext.default': 'regular', 'figure.facecolor': 'white'})
CI_LW = 1.2    # one line width for every confidence interval
SRC = []  # (figure, item, value, source)
def title(ax, letter, text):
    ax.set_title(r'$\mathbf{' + letter + '}$  ' + text, loc='left', pad=4)

# ---------------------------------------------------------------- Figure 3
L6 = [STRIP(l) for l in open(RES/'pc06_v1'/'pc06_v1_log_clean.txt')]
start = next(i for i, l in enumerate(L6) if l.startswith('===== PRIMARY'))
end = next(i for i, l in enumerate(L6) if i > start and l.startswith('===== SENSITIVITY'))
hdr = L6[start+1].split()
TG = ['vessel_density', 'fractal_dimension', 'mean_width', 'arteriolar_width', 'venular_width']
B = {}
for i in range(start+2, end):
    t = L6[i].split()
    for tg in TG:
        if tg in t:
            k = t.index(tg)
            if k == 0: continue  # dose-slope rows (no contrast name)
            d = dict(zip(hdr[2:], t[k+1:]))
            m = re.search(r'\((E\d\d|EG|EH|NE)\)|^(E05|E15|LY|MR)', ' '.join(t[:k]))
            cond = m.group(1) or m.group(2)
            B[(cond, tg)] = dict(mean=float(d['mean_delta']), lo=float(d['ci_lo']), hi=float(d['ci_hi']), mrep=float(d['m_rep']),
                                 mbio=float(d['m_bio']), cls=d['class_m_rep'], line=i+1)
CONDS = [('E05', 'E05, 0.5×', 'dose'), ('E10', 'E10, 1×', 'dose'), ('E15', 'E15, 1.5×', 'dose'),
         ('EG', 'EG, darkening', 'dec'), ('EH', 'EH, hue', 'dec'), ('NE', 'NE, noise', 'dec'),
         ('LY', 'LY, lens', 'phys'), ('MR', 'MR, melanin', 'phys')]
assert len(B) == 40, len(B)
GCOL = {'dose': OI['blue'], 'dec': OI['verm'], 'phys': OI['purple']}
YPOS = {'E05': 0, 'E10': 1, 'E15': 2, 'EG': 3.7, 'EH': 4.7, 'NE': 5.7, 'LY': 7.6, 'MR': 8.6}
TITLES = ['Vessel density', 'Fractal dim.', 'Mean width', 'Arteriolar width', 'Venular width']
XL = (-2.8, 2.3)  # symmetric enough to show both m_bio lines in every panel
fig, axs = plt.subplots(1, 5, figsize=(W, 3.35), sharey=True, sharex=True)
for ax, tg, ttl, let in zip(axs, TG, TITLES, 'abcde'):
    mrep, mbio = B[('E10', tg)]['mrep'], B[('E10', tg)]['mbio']
    ax.axvspan(-1, 1, color='#E6E6E6', lw=0, zorder=0)
    for s in (-1, 1):
        assert XL[0] < s*mbio/mrep < XL[1], ('m_bio outside axis', tg)
        ax.axvline(s*mbio/mrep, color=OI['grey'], lw=0.8, ls=':', zorder=1)
    ax.axvline(0, color=OI['black'], lw=0.5, zorder=1)
    for c, lab, g in CONDS:
        r = B[(c, tg)]; y = YPOS[c]; col = GCOL[g]
        x, lo, hi = r['mean']/mrep, r['lo']/mrep, r['hi']/mrep
        assert XL[0] < lo and hi < XL[1], ('clipped CI', c, tg, lo, hi)
        ax.plot([lo, hi], [y, y], color=col, lw=CI_LW, zorder=2, solid_capstyle='butt')
        mk, mfc = {'sensitive': ('o', col), 'robust': ('o', 'white'), 'inconclusive': ('D', 'white')}[r['cls']]
        ax.plot([x], [y], marker=mk, ms=3.0 if mk == 'o' else 2.8, color=col, mfc=mfc, mec=col, mew=0.8, zorder=3)
        SRC.append(('Fig3', f'{c} {tg} mean/m_rep', round(x, 3), f'pc06 line {r["line"]}: mean {r["mean"]} CI [{r["lo"]}, {r["hi"]}] m_rep {mrep} class {r["cls"]}'))
    SRC.append(('Fig3', f'{tg} m_bio/m_rep', round(mbio/mrep, 3), f'pc06: m_bio {mbio} m_rep {mrep}'))
    title(ax, let, ttl)
    ax.set_xlim(*XL); ax.set_xticks([-2, -1, 0, 1, 2])
    ax.tick_params(axis='y', length=0)
    for sp in ('top', 'right', 'left'): ax.spines[sp].set_visible(False)
axs[0].set_yticks([YPOS[c] for c, _, _ in CONDS]); axs[0].set_yticklabels([lab for _, lab, _ in CONDS])
axs[0].set_ylim(9.15, -1.45)
for (yl, txt) in ((-0.8, 'Pigmentation-\nassociated colour'), (3.2, 'Decomposition of E10'), (6.85, 'Optically\nmotivated models')):
    axs[0].annotate(txt, xy=(0, yl), xycoords=('axes fraction', 'data'), xytext=(-96, 0), textcoords='offset points', fontsize=FS,
                    fontweight='bold', ha='left', va='center', annotation_clip=False)
fig.supxlabel(r'Mean change from control, in repeatability margins ($m_{\mathrm{rep}}$)', fontsize=FS, y=0.135)
leg = [Patch(color='#E6E6E6', label=r'within ±1 $m_{\mathrm{rep}}$'), Line2D([], [], color=OI['grey'], ls=':', lw=0.9, label=r'±between-image variability margin ($m_{\mathrm{bio}}$)'),
       Line2D([], [], color='k', lw=CI_LW, label='95% CI'),
       Line2D([], [], marker='o', ls='', color='k', mfc='white', ms=3.0, mew=0.8, label='robust'),
       Line2D([], [], marker='D', ls='', color='k', mfc='white', ms=2.8, mew=0.8, label='inconclusive'),
       Line2D([], [], marker='o', ls='', color='k', ms=3.0, label='sensitive')]
fig.legend(handles=leg, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.55, -0.015), columnspacing=1.2, handlelength=1.6)
fig.subplots_adjust(left=0.205, right=0.99, top=0.92, bottom=0.265, wspace=0.14)
fig.savefig(OUT/'fig3_experiment_B.png'); fig.savefig(OUT/'fig3_experiment_B.pdf'); plt.close(fig)

# ---------------------------------------------------------------- Figure 4
def read_g(path, numbered):
    G = {'grid': {}, 'scen': {}, 'lam': {}, 'tert': {}}
    lines = [STRIP(l) for l in open(path)]
    sec = None
    for j, raw in enumerate(lines):
        if numbered:
            ln, l = raw.split('|', 1); ln = int(ln)
        else:
            ln, l = j+1, raw
        if l.startswith('===== empirical'): sec = 'lam'; continue
        if l.startswith('===== scenarios'): sec = 'scen'; continue
        if l.startswith('grid (age and camera'): sec = 'grid'; continue
        if l.startswith('===== tertile'): sec = 'tert'; continue
        t = l.split()
        if not t or t[0] not in ('arteriolar_width', 'venular_width'): continue
        tg = t[0]
        if sec in ('scen', 'grid') and len(t) == 9 and t[1] == 'age10' and re.fullmatch(r'[01]\.\d\d', t[2]):
            G['grid'].setdefault(tg, []).append((float(t[2]), float(t[3]), float(t[4]), float(t[5]), ln)); continue
        if sec == 'lam' and len(t) == 6:
            G['lam'][tg] = dict(est=float(t[2]), lo=float(t[3]), hi=float(t[4]), line=ln)
        elif sec == 'scen' and len(t) > 1 and t[1] == 'age10':
            m = re.match(r'(arteriolar_width|venular_width)\s+age10\s+(.+?)\s+(NaN|[-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s', l.strip())
            if m and re.search('[a-z]', m.group(2)): G['scen'][(tg, m.group(2))] = dict(lam=m.group(3), b=float(m.group(4)), lo=float(m.group(5)), hi=float(m.group(6)), line=ln)
        elif sec == 'tert' and 'RPS' in t:
            m = re.match(r'(arteriolar_width|venular_width)\s+RPS tertile \(pre-registered\)\s+(.+?)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)$', l.strip())
            if m: G['tert'][(tg, m.group(2))] = dict(b=float(m.group(3)), lo=float(m.group(4)), hi=float(m.group(5)), line=ln)
    return G
G9 = read_g(RES/'pc09_v1'/'pc09_v1_log_clean.txt', False)
G13 = read_g(RES/'pc13_v1'/'pc13_v1_extract_for_figures.txt', True)
EMP = 'empirical biomarker-specific lambda'
for nm, G in (('PC09', G9), ('PC13', G13)):
    assert all(len(G['grid'][t]) == 21 for t in ('arteriolar_width', 'venular_width')), nm
    assert len(G['lam']) == 2 and len([k for k in G['tert'] if k[0] == 'arteriolar_width']) == 7, (nm, G['lam'], G['tert'].keys())
    for t in ('arteriolar_width', 'venular_width'):
        g = {round(x[0], 2): x for x in G['grid'][t]}
        b0, b1 = G['scen'][(t, 'hue only')]['b'], G['scen'][(t, 'full transfer (pre-registered)')]['b']
        assert abs(g[0.0][1] - b0) < 1e-9 and abs(g[1.0][1] - b1) < 1e-9, (nm, t)            # grid ends = scenario rows
        e = G['scen'][(t, EMP)]; lam = G['lam'][t]['est']
        assert abs(float(e['lam']) - lam) < 1e-4 and abs(e['b'] - (b0 + lam*(b1 - b0))) < 2e-3, (nm, t, e, lam)  # empirical row on the line
    a = G['tert']
    tb0, tb1 = a[('arteriolar_width', 'hue only')]['b'], a[('arteriolar_width', 'full transfer')]['b']
    assert abs(a[('arteriolar_width', 'empirical lambda')]['b'] - (tb0 + G['lam']['arteriolar_width']['est']*(tb1 - tb0))) < 2e-3, (nm, 'tertile')

# regression n per panel (complete covariates and a valid width; PC12 log: same models, same n)
ROWS = [('Pre-registered sample\n(2,425 originals)', G9, 'pc09', ('1,184', '1,163')), ('Without 63 low-resolution\nimages (post hoc; 2,362)', G13, 'pc13', ('1,148', '1,148'))]
fig, axs = plt.subplots(2, 3, figsize=(W, 5.5), sharex=True)
def marks(ax, x0, y0, x1, y1, xe, ye, elo=None, ehi=None, label=False):
    ax.plot([x0], [y0], 'o', color=OI['blue'], ms=4, zorder=4)
    ax.plot([x1], [y1], 's', color=OI['blue'], ms=4.2, zorder=4)
    if elo is not None:
        ax.errorbar([xe], [ye], yerr=[[ye-elo], [ehi-ye]], fmt='D', color=OI['orange'], mec='k', mew=0.5, ms=4.5, lw=CI_LW, capsize=1.8, zorder=5)
    else:
        ax.plot([xe], [ye], 'D', color=OI['orange'], mec='k', mew=0.5, ms=4.5, zorder=5)
    if label:
        ax.annotate('hue correction', xy=(x0, y0), xytext=(4, 22), textcoords='offset points', fontsize=FS, ha='left', va='bottom', color=OI['blue'],
                    arrowprops=dict(arrowstyle='-', color=OI['blue'], lw=0.6))
        ax.annotate('pre-registered', xy=(x1, y1), xytext=(-2, -22), textcoords='offset points', fontsize=FS, ha='right', va='top', color=OI['blue'],
                    arrowprops=dict(arrowstyle='-', color=OI['blue'], lw=0.6))
for r, (rlab, G, src, ncc) in enumerate(ROWS):
    for c, tg in enumerate(['arteriolar_width', 'venular_width']):
        ax = axs[r, c]; g = np.array([x[:4] for x in G['grid'][tg]]); u = G['scen'][(tg, 'no correction')]; lam = G['lam'][tg]; e = G['scen'][(tg, EMP)]
        ax.axvspan(lam['lo'], max(lam['hi'], lam['lo'] + 0.008), color=OI['orange'], alpha=0.25, lw=0)
        ax.axhspan(u['lo'], u['hi'], color='#D9D9D9', alpha=0.6, lw=0)
        ax.axhline(u['b'], color=OI['grey'], lw=1.0, ls='--')
        ax.axhline(0, color='k', lw=0.6)
        ax.fill_between(g[:, 0], g[:, 2], g[:, 3], color=OI['blue'], alpha=0.2, lw=0)
        ax.plot(g[:, 0], g[:, 1], color=OI['blue'], lw=1.4)
        marks(ax, 0, g[0, 1], 1, g[-1, 1], lam['est'], e['b'])
        ax.text(0.98, 0.98, f'complete cases, n = {ncc[c]}', transform=ax.transAxes, fontsize=FS, color=OI['grey'], ha='right', va='top')
        for x in G['grid'][tg]: SRC.append(('Fig4', f'{src} {tg} age lambda {x[0]:.2f}', x[1], f'{src} line {x[4]}: CI [{x[2]}, {x[3]}]'))
        SRC.append(('Fig4', f'{src} {tg} age uncorrected', u['b'], f'{src} line {u["line"]}: CI [{u["lo"]}, {u["hi"]}]'))
        SRC.append(('Fig4', f'{src} {tg} empirical lambda', lam['est'], f'{src} line {lam["line"]}: CI [{lam["lo"]}, {lam["hi"]}]'))
        SRC.append(('Fig4', f'{src} {tg} age at empirical lambda', e['b'], f'{src} line {e["line"]}: CI [{e["lo"]}, {e["hi"]}]'))
    ax = axs[r, 2]; tg = 'arteriolar_width'
    u = G['tert'][(tg, 'no correction')]
    ax.axhspan(u['lo'], u['hi'], color='#D9D9D9', alpha=0.6, lw=0); ax.axhline(u['b'], color=OI['grey'], lw=1.0, ls='--'); ax.axhline(0, color='k', lw=0.6)
    lam = G['lam'][tg]
    ax.axvspan(lam['lo'], max(lam['hi'], lam['lo'] + 0.008), color=OI['orange'], alpha=0.25, lw=0)
    pts = [(0.0, 'hue only'), (0.04, 'partial 0.04'), (0.10, 'partial 0.10'), (0.20, 'partial 0.20'), (1.0, 'full transfer')]
    ax.plot([p[0] for p in pts], [G['tert'][(tg, p[1])]['b'] for p in pts], color=OI['blue'], lw=0.8, alpha=0.6)
    for x, k in pts:
        v = G['tert'][(tg, k)]
        ax.errorbar([x], [v['b']], yerr=[[v['b']-v['lo']], [v['hi']-v['b']]], fmt='s' if x == 1 else 'o', color=OI['blue'], ms=4, lw=CI_LW, capsize=1.8, zorder=4)
        SRC.append(('Fig4', f'{src} tertile {k}', v['b'], f'{src} line {v["line"]}: CI [{v["lo"]}, {v["hi"]}]'))
    ev = G['tert'][(tg, 'empirical lambda')]
    marks(ax, 0, G['tert'][(tg, 'hue only')]['b'], 1, G['tert'][(tg, 'full transfer')]['b'], lam['est'] + 0.015, ev['b'], ev['lo'], ev['hi'])
    SRC.append(('Fig4', f'{src} tertile empirical lambda', ev['b'], f'{src} line {ev["line"]}: CI [{ev["lo"]}, {ev["hi"]}] (drawn 0.015 right of lambda {lam["est"]} for visibility)'))
    SRC.append(('Fig4', f'{src} tertile uncorrected', u['b'], f'{src} line {u["line"]}: CI [{u["lo"]}, {u["hi"]}]'))
    ax.text(0.98, 0.98, 'all originals', transform=ax.transAxes, fontsize=FS, color=OI['grey'], ha='right', va='top')
    axs[r, 0].set_ylabel(rlab, fontsize=FS, labelpad=4)
TT = ['Arteriolar width,\nage per 10 years', 'Venular width,\nage per 10 years', 'Arteriolar width, highest\nminus lowest RPS tertile']
for c in range(3):
    lo = min(axs[0, c].get_ylim()[0], axs[1, c].get_ylim()[0]); hi = max(axs[0, c].get_ylim()[1], axs[1, c].get_ylim()[1])
    for r in range(2): axs[r, c].set_ylim(lo, hi + 0.16*(hi - lo))
for (r, c), let in zip([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)], 'abcdef'):
    ax = axs[r, c]
    title(ax, let, TT[c] if r == 0 else '')
    ax.set_xlim(-0.04, 1.04); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
    for sp in ('top', 'right'): ax.spines[sp].set_visible(False)
fig.supxlabel('Lightness transfer λ (0 = hue correction only; 1 = full transfer)', fontsize=FS, y=0.142)
fig.text(0.005, 0.56, 'Coefficient (AutoMorph units, AU)', rotation=90, va='center', fontsize=FS)
leg = [Line2D([], [], color=OI['blue'], lw=1.4, label='scenario-adjusted coefficient (95% CI)'),
       Line2D([], [], color=OI['grey'], ls='--', lw=1.0, label='no colour correction (grey: 95% CI)'),
       Line2D([], [], marker='D', ls='', color=OI['orange'], mec='k', mew=0.5, ms=4.5, label='empirically informed λ (strip: 95% CI)'),
       Line2D([], [], marker='o', ls='', color=OI['blue'], ms=4, label='λ = 0, hue correction only'),
       Line2D([], [], marker='s', ls='', color=OI['blue'], ms=4.2, label='λ = 1, full-transfer correction')]
fig.legend(handles=leg, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.55, -0.005), columnspacing=2.0, handlelength=1.6)
fig.subplots_adjust(left=0.135, right=0.99, top=0.9, bottom=0.215, hspace=0.22, wspace=0.32)
fig.savefig(OUT/'fig4_experiment_G.png'); fig.savefig(OUT/'fig4_experiment_G.pdf'); plt.close(fig)

with open(OUT/'figures_3_4_values.txt', 'w') as f:
    for s in SRC: f.write(' | '.join(map(str, s)) + '\n')
print('plotted values:', len(SRC)); print('written:', sorted(p.name for p in OUT.glob('fig[34]_*')))
