# Builds the Supplementary Materials (Table S1, Section S2) for Paper C from the PC02 log.
import json, docx
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT
import re, sys
LOG = sys.argv[1] if len(sys.argv) > 1 else 'results/pc02_v1/pc02_v1_log_clean.txt'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'submission/Paper_C_Supplementary.docx'
L = open(LOG).read().split('\n')
def parse(start):
    rows = {}
    i = next(k for k, l in enumerate(L) if start in l) + 2
    while True:
        parts = L[i].split('\t', 2)
        if len(parts) < 3: break
        m = re.match(r'\s*(.+?)\s+(vessel_density|fractal_dimension|mean_width|arteriolar_width|venular_width|arteriolar_tortuosity|venular_tortuosity|arteriolar_fd|venular_fd|crae|crve)\s+(.*)', parts[2])
        if not m: break
        f = m.group(3).split(); cls = re.findall(r'(sensitive \(unadjusted\)|sensitive|robust|inconclusive)', m.group(3))
        rows[(m.group(1).strip(), m.group(2))] = dict(n=int(f[0]), mean=float(f[1]), lo=float(f[2]), hi=float(f[3]), dsd=float(f[6]), crep=cls[0], cbio=cls[1])
        i += 1
    return rows
A = parse('PRIMARY (plausibility')
B = parse('SENSITIVITY (no bounds)')
assert all(A[k]['crep'] == B[k]['crep'] for k in A if k[1] in ('vessel_density','fractal_dimension','mean_width','arteriolar_width','venular_width'))
d=docx.Document()
s=d.sections[0]; s.page_width,s.page_height=Cm(21),Cm(29.7)
for m in ('left_margin','right_margin','top_margin','bottom_margin'): setattr(s,m,Cm(2.2))
st=d.styles['Normal']; st.font.name='Calibri'; st.font.size=Pt(10.5)
st.paragraph_format.space_after=Pt(6)
for h,sz in (('Heading 1',14),('Heading 2',12)):
    d.styles[h].font.name='Calibri'; d.styles[h].font.size=Pt(sz); d.styles[h].font.color.rgb=None
def para(t,bold_lead=None,size=None,align=None,italic=False):
    p=d.add_paragraph()
    if bold_lead: r=p.add_run(bold_lead); r.bold=True
    r=p.add_run(t); r.italic=italic
    if size:
        for r in p.runs: r.font.size=Pt(size)
    if align is not None: p.alignment=align
    return p
def table(header,rows,widths,size=9,keep=False):
    t=d.add_table(rows=1,cols=len(header)); t.style='Table Grid'
    for i,h in enumerate(header):
        c=t.rows[0].cells[i]; c.text=''; r=c.paragraphs[0].add_run(h); r.bold=True; r.font.size=Pt(size)
    for row in rows:
        cs=t.add_row().cells
        for i,v in enumerate(row):
            cs[i].text=''; r=cs[i].paragraphs[0].add_run(v); r.font.size=Pt(size)
    for row in t.rows:
        for i,w in enumerate(widths):
            row.cells[i].width=Cm(w)
            for p in row.cells[i].paragraphs: p.paragraph_format.space_after=Pt(0); p.paragraph_format.keep_with_next=keep
    t.autofit=False
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    g=t._tbl.tblGrid
    for gc,w in zip(g.findall(qn('w:gridCol')),widths): gc.set(qn('w:w'),str(int(w*567)))
    tp=t._tbl.tblPr
    # fixed layout is already set by t.autofit = False above
    d.add_paragraph().paragraph_format.space_after=Pt(0)
    return t

p=para('Supplementary Materials',size=16); p.runs[0].bold=True
para('Biology or Measurement? How Pigmentation-Associated Fundus Colour Affects AI-Derived Retinal Vascular Biomarkers',italic=True,size=12)
para('Samarth Mishra, Independent Researcher, Cupertino, CA, USA. Correspondence: samarthmishra208@gmail.com')
para('Contents: Table S1, protocol amendments; Section S2, pilot of experiment B (Tables S2 and S3); Section S3, supplementary methods; Section S4, supplementary results (Tables S4 to S10). Abbreviations and units follow the main text; widths are in AutoMorph units (AU).')

d.add_heading('Table S1. Protocol amendments',level=1)
para('The protocol (version 1) was written on 5 December 2026 at 15:49 PST. Every amendment was added to the same document with its date, time and reason before the data it affects were analysed. All times are PST on 5 December 2026. The full text of each amendment is in preregistration.md in the project repository. The third column was reworded on 8 December 2026 to distinguish recoloured and pilot copies from the unmodified originals, whose AutoMorph features existed from earlier work (main text, Section 2.1); the amendments themselves are unchanged.')
S1=[
('1','15:52','Only mock tests of the code on synthetic images. No BRSET image recoloured, no RPS computed, no notebook run on real data.','Melanin and lens magnitudes defined in log linear background RGB, using the chromatic projection (equal-gain part removed), instead of RPS units. Empirical condition E (observed high-minus-low RPS tertile colour difference, within camera) always included. Manipulation checks redefined. JPEG quality 95 with 4:4:4 chroma for every condition; noise fitted on pooled pilot originals; two-stage run order.'),
('2','16:13','Only mock tests on synthetic images (full pilot notebook with AutoMorph replaced by a stub).','Residual noise estimator replaces a patch-variance estimator that confused image structure with noise. Added noise restricted to the field of view. Colour statistics restricted to the field of view for every condition. Manipulation check (b) changed to: achieved change in log background colour within 10% (or 0.02) of the intended log transmittance per channel, because RPS is not invariant to lightness.'),
('3','17:26','No AutoMorph vessel feature of any recoloured or pilot copy. The pilot segmentation run was still in progress and nothing from it had been seen. AutoMorph features of the unmodified originals existed from earlier work (main text, Section 2.1).','Plausibility bounds (median ± 5 robust SD over the 2,425 originals) set to missing before differences are formed, with an unbounded sensitivity analysis. Two-sided bootstrap p-value and Holm correction across the five primary biomarkers. ICC defined as ICC(2,1). Dose-response slope defined. Secondary biomarkers classified without Holm correction and labelled unadjusted.'),
('4','19:08','Pilot colour statistics, AutoMorph quality grades and segmentation counts (Section S2). No vessel feature of any recoloured copy existed.','Full-run conditions replaced by E05, E10, E15, EG, EH, NE, LY and MR (main text, Table 2). Contrasts K1 to K4 defined on E. Pilot reported separately and descriptively. Experiment G uses L* and the chromatic projection on E instead of RPS. H-mel renamed H-pig. Experiment C additions fixed before any experiment-C result: Bland–Altman analysis, error regressed on RPS, L* and the E projection, precision and IoU. Experiment B: analysis excluding reject-graded copies, missing-value counts, and 90% confidence intervals.'),
]
table(['Amendment','Written (PST)','What had been seen when written','Main changes'],S1,[2.4,1.7,4.5,8.0])

d.add_heading('Section S2. Pilot of experiment B (50 images)',level=1)
d.add_heading('S2.1. Design',level=2)
para('The first 50 of the 300 experiment-B images (50 patients) received eight pilot conditions, defined by the protocol as amended by Amendments 1 to 3: the optical melanin model at +1, +2 and +3 SD of the chromatic melanin projection (MEL1 to MEL3); gain-only darkening with the luminance change of MEL3 (GAIN3); the hue change of MEL3 at constant luminance (HUE3); the noise of MEL3 alone (NOISE3); lens yellowing (LY); and the empirical direction E, identical to E10 of the full run. In the run logs these conditions are named M1, M2, M3, G3, H3, N3, LY and E. The controls were the re-encoded originals (P0). Segmentation ran on Kaggle (notebook PC01) and features were computed with AutoMorph M3 (notebook PC02). Amendment 4 was written after the PC01 colour statistics were seen and before PC02 produced any vessel feature. As Amendment 4 specifies, the pilot is descriptive and is not pooled with the full run.')
d.add_heading('S2.2. Technical checks',level=2)
para('All technical criteria passed. (a) MEL3 moved RPS by +1.92 P0 SD (reported only). (b) The achieved change in log background colour matched the intended log transmittance: E achieved (−0.732, −0.318, +0.677) against (−0.732, −0.319, +0.676) for red, green and blue; MEL3 achieved (−1.870, −2.721, −4.456) against (−1.877, −2.724, −4.892), with the blue channel just inside the 10% tolerance. All 400 pilot inputs were segmented. Segmentation took 17.59 GPU seconds per input per GPU, within the pre-set limit of 18.45.')
d.add_heading('S2.3. Colour statistics',level=2)
para('The pilot found that the optical melanin model does not describe pigmentation in BRSET. In chromaticity, the observed high-minus-low RPS tertile direction (E) was opposite to the melanin direction (cosine −0.9999): more pigmented BRSET fundi lost red relative to blue, whereas the uniform double-pass absorber removed blue most. The calibrated melanin strengths were far outside the observed range: MEL3 lowered background L* by 34.0, while the whole low-to-high RPS tertile difference was 12.1. RPS moved more under gain-only darkening than under MEL3, and in the opposite direction under the hue-only change, so RPS tracks lightness strongly. The fitted noise model was very small (a ≈ 3 × 10⁻⁶, b ≈ 0), so NOISE3 changed almost nothing. These findings led to Amendment 4 (Table S1).')
para('Table S2. ',bold_lead=None).runs[0].bold=True
d.paragraphs[-1].add_run('Median change from the control over the 50 pilot images in background lightness and RPS, and the share of copies whose AutoMorph quality grade changed. The RPS SD of the 300 control images is 12.18. No copy was graded reject.')
S2=[('MEL1','−14.3','+5.6','+0.46','2%'),('MEL2','−25.4','+13.8','+1.13','10%'),('MEL3','−34.0','+23.4','+1.92','26%'),('GAIN3','−34.2','+32.4','+2.66','8%'),('HUE3','+0.28','−20.1','−1.65','24%'),('NOISE3','0.0','+0.0006','+0.0001','2%'),('LY','−3.6','−3.8','−0.31','2%'),('E','−10.8','+24.8','+2.04','16%')]
table(['Condition','ΔL*','ΔRPS','ΔRPS (control SD)','Quality grade changed'],S2,[2.6,2.4,2.4,3.4,3.6])

d.add_heading('S2.4. Biomarker changes',level=2)
cond=[('MEL1','M1'),('MEL2','M2'),('MEL3','K1 melanin (M3)'),('GAIN3','K2 gain only (G3)'),('HUE3','K3 hue only (H3)'),('NOISE3','K4 noise only (N3)'),('LY','LY lens'),('E','E empirical')]
tg=[('vessel_density',1e3,2),('fractal_dimension',1e3,2),('mean_width',1,2),('arteriolar_width',1,2),('venular_width',1,2)]
C={'robust':'R','sensitive':'S','inconclusive':'I'}
def f(x,dp): 
    s=f'{x:.{dp}f}'; s=s.replace('-','−')
    return '−0.00' if s=='−0.00' else s
rows=[]
for lab,key in cond:
    r=[lab]
    for t,sc,dp in tg:
        v=A[(key,t)]
        r.append(f"{f(v['mean']*sc,dp)} ({f(v['lo']*sc,dp)}, {f(v['hi']*sc,dp)}) {C[v['crep']]}")
    rows.append(r)
para('Table S3. ').runs[0].bold=True; d.paragraphs[-1].paragraph_format.keep_with_next=True
d.paragraphs[-1].add_run('Mean change from the control (95% CI) in the pilot, with plausibility bounds applied; n = 44 to 50 images per cell. R = robust, S = sensitive, I = inconclusive (against m'); d.paragraphs[-1].add_run('rep').font.subscript=True; d.paragraphs[-1].add_run('). The analysis without bounds gave the same classification in every cell.')
table(['Condition','Vessel density (×10⁻³)','Fractal dimension (×10⁻³)','Mean width (AU)','Arteriolar width (AU)','Venular width (AU)'],rows,[1.7,3.0,3.0,2.9,3.0,3.0],size=8,keep=True)
print([ (A[(k,t)]['n']) for _,k in cond for t,_,_ in tg])
para('At the realistic strength E, vessel density, fractal dimension and mean width were robust, and arteriolar and venular widths fell by 0.20 and 0.35 between-image SD, outside the repeatability margin. Under MEL3 and GAIN3, all A/V widths fell by 1.4 to 1.8 between-image SD, and vessel density and fractal dimension by up to 1.7 between-image SD. Over MEL1 to MEL3, the change per SD step of the chromatic melanin projection was −0.0095 for vessel density, −0.031 for fractal dimension, −0.58 AU for mean width, −6.59 AU for arteriolar width and −5.80 AU for venular width (−6.4, −7.7, −0.38, −2.6 and −2.1 repeatability margins).')
d.add_heading('S2.5. Hypotheses under the pilot conditions',level=2)
para('With MEL3, GAIN3, HUE3 and NOISE3 as contrasts K1 to K4, H-bin was not supported, because vessel density and fractal dimension were sensitive under GAIN3 and HUE3. H-AV was supported. H-pig was not supported: the difference between the A/V and binary families under MEL3 was −2.81 repeatability margins (95% CI −4.60 to −0.85), because the vessel-density margin is small (0.0015); in between-image SD units, vessel density, fractal dimension and both A/V widths each moved by about 1.5 to 1.7 SD (mean width by 0.17 SD). Without plausibility bounds the difference was −2.70 (−4.67 to −0.53). These conditions were far outside the natural range and are not used for the confirmatory tests, which come from the full run with the conditions of Amendment 4.')
# Sections S3 and S4 (material moved from the main text), rendered from docs/supplement_S3_S4.md
import copy, os, re, subprocess, tempfile
S34 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'supplement_S3_S4.md')
SUBRE = re.compile(r'(?<![\w])(m|b|T|B|λ)_(rep|bio|hue|light|L|H|R|G|B|E|i)(?!\w)')
def runs(p, text, size=None):
    text = text.replace('\\_', '_').replace('\\*', '*')
    for k, part in enumerate(re.split(r'\*\*', text)):
        if not part: continue
        pieces, last = [], 0
        for mm in SUBRE.finditer(part):
            pieces += [(part[last:mm.start()] + mm.group(1), False), (mm.group(2), True)]; last = mm.end()
        pieces.append((part[last:], False))
        for txt, sub in pieces:
            if not txt: continue
            r = p.add_run(txt); r.bold = (k % 2 == 1)
            if sub: r.font.subscript = True
            if size: r.font.size = Pt(size)
def omml(tex):
    with tempfile.TemporaryDirectory() as tmp:
        md = os.path.join(tmp, 'e.md'); ed = os.path.join(tmp, 'e.docx')
        open(md, 'w').write('$$' + tex + '$$'); subprocess.run(['pandoc', md, '-o', ed], check=True)
        M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}oMathPara'
        return [q._p.find('.//' + M) for q in docx.Document(ed).paragraphs if q._p.find('.//' + M) is not None][0]
d.add_page_break()
lines = open(S34).read().split('\n'); k = 0
while k < len(lines):
    ln = lines[k]
    if ln.startswith('# '): d.add_heading(ln[2:], level=1)
    elif ln.startswith('## '): d.add_heading(ln[3:], level=2)
    elif ln.startswith('```latex'):
        tex = lines[k + 1]; k += 2
        p = d.add_paragraph(); p._p.append(copy.deepcopy(omml(tex))); p.alignment = 1
    elif ln.startswith('|'):
        rows = []
        while k < len(lines) and lines[k].startswith('|'):
            cells = [c.strip() for c in lines[k].strip().strip('|').split('|')]
            if not all(set(c) <= set('- ') for c in cells): rows.append(cells)
            k += 1
        k -= 1
        t = d.add_table(rows=0, cols=len(rows[0])); t.style = 'Table Grid'
        for ri, row in enumerate(rows):
            cs = t.add_row().cells
            for ci, v in enumerate(row):
                cs[ci].text = ''; pp = cs[ci].paragraphs[0]; pp.paragraph_format.space_after = Pt(0)
                runs(pp, ('**' + v + '**') if ri == 0 else v, size=8.5)
                pp.paragraph_format.keep_with_next = ri < len(rows) - 1
        d.add_paragraph().paragraph_format.space_after = Pt(0)
    elif ln.strip():
        p = d.add_paragraph(); runs(p, ln)
        if ln.startswith('**Table S'): p.paragraph_format.keep_with_next = True
    k += 1
z=d.settings.element.find('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}zoom')
if z is not None and z.get('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}percent') is None:
    z.set('{http://schemas.openxmlformats.org/wordprocessingml/2006/main}percent','100')
d.save(OUT)
