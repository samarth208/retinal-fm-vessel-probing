# Builds the submission DOCX of Paper C from the Claude Doc export.
# Usage: python3 tools/build_manuscript_docx.py export.docx figures/ submission/Paper_C_manuscript.docx
# Steps: clean title; author block; replace "[Figure N image: ...]" placeholders with the figure PNGs;
# convert LaTeX equation paragraphs (style "Code") to native Word equations via pandoc.
import copy, os, re, subprocess, sys, tempfile
import docx
from docx.shared import Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.text.paragraph import Paragraph

src, figdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = docx.Document(src)
P = d.paragraphs

# 1. Title without "(draft)"
assert P[0].text.startswith('Biology or Measurement?')
for r in P[0].runs:
    r.text = r.text.replace(' (draft)', '')

# 2. Author block replaces the date line
dl = P[1]
assert 'Samarth Mishra' in dl.text
for r in list(dl.runs):
    r._r.getparent().remove(r._r)
dl.add_run('Samarth Mishra').bold = True
aff = copy.deepcopy(dl._p); dl._p.addnext(aff)
corr = copy.deepcopy(dl._p); aff.addnext(corr)
for el, text in ((aff, 'Independent Researcher, Cupertino, CA, USA'),
                 (corr, 'Correspondence: samarthmishra208@gmail.com')):
    p = Paragraph(el, dl._parent)
    p.runs[0].text = text; p.runs[0].bold = False

# 3. Figures
sec = d.sections[0]
width = min(sec.page_width - sec.left_margin - sec.right_margin, Cm(16.5))
n_fig = 0
for p in d.paragraphs:
    m = re.match(r'\[Figure (\d+) image: figures/(.+?)\]', p.text.strip())
    if not m:
        continue
    for r in list(p.runs):
        r._r.getparent().remove(r._r)
    p.add_run().add_picture(os.path.join(figdir, m.group(2)), width=width)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    n_fig += 1
assert n_fig == 5, n_fig

# 4. Equations
eqp = [p for p in d.paragraphs if p.style.name == 'Code' and '\\' in p.text]
with tempfile.TemporaryDirectory() as tmp:
    md = os.path.join(tmp, 'eq.md'); ed = os.path.join(tmp, 'eq.docx')
    open(md, 'w').write('\n\n'.join('$$' + p.text + '$$' for p in eqp))
    subprocess.run(['pandoc', md, '-o', ed], check=True)
    M = '{http://schemas.openxmlformats.org/officeDocument/2006/math}oMathPara'
    maths = [q._p.find('.//' + M) for q in docx.Document(ed).paragraphs]
    maths = [m for m in maths if m is not None]
assert len(maths) == len(eqp) == 3, (len(maths), len(eqp))
for p, m in zip(eqp, maths):
    for r in list(p._p):
        if r.tag.endswith('}r'):
            p._p.remove(r)
    p.style = d.styles['Normal']
    p._p.append(copy.deepcopy(m))
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

d.save(out)
print('saved', out, '| figures', n_fig, '| equations', len(eqp))
