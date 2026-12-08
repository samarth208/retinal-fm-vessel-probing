"""Paper C, Figure 1: conceptual measurement framework (no data). 17.0 cm wide, text >= 8 pt, Okabe-Ito colours, 600 dpi PNG + PDF.
Biology route: age, pigmentation and disease -> vessel anatomy -> biomarker. Measurement routes: age, pigmentation, disease and camera ->
fundus appearance -> biomarker (B, C) and -> quality grade -> which images count (C); camera and image size -> width scale -> width
biomarkers (post hoc, dashed). Camera has no arrow to anatomy. Pigmentation -> anatomy is dotted (hypothesised); biomarker -> clinical conclusions is experiment G.
Usage: python make_figure_1.py <paper_c_root>"""
import sys, pathlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.'); OUT = ROOT/'figures'; OUT.mkdir(exist_ok=True)
FS = 8; W = 17.0/2.54
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': FS, 'savefig.dpi': 600, 'pdf.fonttype': 42, 'figure.facecolor': 'white'})
OI = dict(blue='#0072B2', orange='#E69F00', verm='#D55E00', grey='#555555', light='#E6E6E6')
fig, ax = plt.subplots(figsize=(W, 3.9)); ax.set_xlim(0, 100); ax.set_ylim(0, 58); ax.axis('off')
N = {}
def node(key, x, y, w, h, text, sub=None, kind='plain'):
    ec = {'plain': OI['grey'], 'meas': OI['verm'], 'posthoc': OI['verm']}[kind]
    fc = {'plain': 'white', 'meas': '#FBE3D6', 'posthoc': 'white'}[kind]
    ls = '--' if kind == 'posthoc' else '-'
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.3,rounding_size=1.2', ec=ec, fc=fc, lw=1.0, ls=ls))
    two = bool(sub) and '\n' in sub
    ax.text(x, y + (2.5 if two else 1.3 if sub else 0), text, ha='center', va='center', fontsize=FS, fontweight='bold' if kind != 'plain' or sub else 'normal')
    if sub: ax.text(x, y - (1.5 if two else 2.0), sub, ha='center', va='center', fontsize=FS, color=OI['grey'], linespacing=1.15)
    N[key] = (x, y, w, h)
def arrow(a, b, kind='plain', ls='-', rad=0.0, sa='bottom', ea='top', dx_a=0, dx_b=0):
    xa, ya, wa, ha = N[a]; xb, yb, wb, hb = N[b]
    p0 = (xa + dx_a, ya - ha/2 - 0.4) if sa == 'bottom' else (xa + wa/2 + 0.4, ya)
    p1 = (xb + dx_b, yb + hb/2 + 0.4) if ea == 'top' else (xb - wb/2 - 0.4, yb)
    col = OI['verm'] if kind == 'meas' else OI['grey']
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=9, lw=1.6 if kind == 'meas' else 0.9, color=col, ls=ls,
                                 connectionstyle=f'arc3,rad={rad}', shrinkA=0, shrinkB=0))
# top row: what differs between people and images
node('age', 9, 52, 13, 5, 'Age'); node('pig', 28, 52, 16, 5, 'Pigmentation'); node('dis', 47, 52, 13, 5, 'Disease')
node('cam', 80, 52, 30, 5, 'Camera, exposure, image size')
# middle row
node('anat', 11, 31, 20, 8, 'Vessel anatomy', 'the biology')
node('app', 38, 31, 24, 8, 'Fundus appearance', 'lightness and hue', kind='meas')
node('qual', 66, 31, 24, 8, 'Quality grade', 'image quality assessment')
node('scale', 89, 31, 19, 8, 'Width scale', 'image resolution\nand calibration', kind='posthoc')
# bottom row
node('bio', 42, 7, 36, 8, 'AutoMorph biomarker', 'vessel density, FD, A/V widths')
node('concl', 84, 7, 25, 8, 'Clinical conclusions', 'associations (G)')
for s in ('age', 'dis'): arrow(s, 'anat')
arrow('pig', 'anat', ls=':')  # hypothesised biological route
for s, dx in (('age', -8), ('pig', -4), ('dis', 0), ('cam', 6)): arrow(s, 'app', dx_b=dx)
arrow('cam', 'scale', ls='--', dx_a=9, dx_b=0)
arrow('anat', 'bio', dx_b=-14)
arrow('app', 'bio', kind='meas', dx_a=2, dx_b=-2)
arrow('qual', 'bio', kind='meas', dx_a=-2, dx_b=10)
arrow('scale', 'bio', kind='meas', ls='--', dx_a=-4, dx_b=17)
xb, yb, wb, hb = N['bio']; xc, yc, wc, hc = N['concl']
ax.add_patch(FancyArrowPatch((xb + wb/2 + 0.4, yb), (xc - wc/2 - 0.6, yc), arrowstyle='-|>', mutation_scale=9, lw=0.9, color=OI['grey'], shrinkA=0, shrinkB=0))
xa, ya, wa, ha = N['app']; xq, yq, wq, hq = N['qual']
ax.add_patch(FancyArrowPatch((xa + wa/2 + 0.4, ya), (xq - wq/2 - 0.6, yq), arrowstyle='-|>', mutation_scale=9, lw=1.6, color=OI['verm'], shrinkA=0, shrinkB=0))
lab = dict(fontsize=FS, ha='center', va='center')
ax.text(15.5, 19.0, 'biology', color=OI['grey'], **lab)
ax.text(31.0, 18.5, 'measurement\nerror (B, C)', color=OI['verm'], **lab)
ax.text(48.5, 18.5, 'which\nimages are\nanalysed (C)', color=OI['verm'], **lab)
ax.text(85.5, 18.5, 'conversion to AU\n(post hoc)', color=OI['verm'], **lab)
ax.text(1.0, 4.0, 'dotted: hypothesised\ndashed: post hoc', fontsize=FS, ha='left', va='center', color=OI['grey'])
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
fig.savefig(OUT/'fig1_framework.png'); fig.savefig(OUT/'fig1_framework.pdf'); plt.close(fig)
print('written', sorted(p.name for p in OUT.glob('fig1_*')))
