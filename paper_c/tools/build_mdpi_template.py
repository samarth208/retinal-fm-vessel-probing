"""Rebuild the Paper C manuscript in the official MDPI Bioengineering Word template.

Usage: python3 build_mdpi_template.py NEUTRAL.docx bioengineering-template.dot OUT.docx

NEUTRAL.docx is the output of build_manuscript_docx.py (figures and equations embedded).
The template is MDPI's own file; it is used only for journal submission and is never
committed to the repository (MDPI: templates may not be posted on preprint servers or websites).
"""
import sys, zipfile, copy, re, shutil, tempfile, os
from lxml import etree

NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
W = '{%s}' % NS['w']; R = '{%s}' % NS['r']; M = '{%s}' % NS['m']
src, tpl, out = sys.argv[1:4]

tmp = tempfile.mkdtemp()
td, sd = os.path.join(tmp, 't'), os.path.join(tmp, 's')
zipfile.ZipFile(tpl).extractall(td)
zipfile.ZipFile(src).extractall(sd)

tdoc = etree.parse(os.path.join(td, 'word/document.xml'))
sdoc = etree.parse(os.path.join(sd, 'word/document.xml'))
tbody = tdoc.getroot().find(W + 'body')
sbody = sdoc.getroot().find(W + 'body')
tkids = list(tbody); skids = [e for e in sbody if e.tag != W + 'sectPr']

def text(e): return ''.join(e.itertext())
def style(e):
    s = e.find(W + 'pPr/' + W + 'pStyle'); return s.get(W + 'val') if s is not None else None

def clean_runs(p):
    """Return copies of runs/maths of paragraph p with only b, i, vertAlign kept in rPr."""
    out = []
    for ch in p:
        if ch.tag == W + 'pPr': continue
        c = copy.deepcopy(ch)
        for rpr in c.iter(W + 'rPr'):
            if rpr.getparent().tag == W + 'r' or rpr.getparent().tag == W + 'pPr':
                for k in list(rpr):
                    if k.tag not in (W + 'b', W + 'i', W + 'vertAlign', W + 'bCs', W + 'iCs'):
                        rpr.remove(k)
        out.append(c)
    return out

def new_p(style_id, runs, extra_ppr=None):
    p = etree.Element(W + 'p'); ppr = etree.SubElement(p, W + 'pPr')
    etree.SubElement(ppr, W + 'pStyle').set(W + 'val', style_id)
    for e in (extra_ppr or []): ppr.append(e)
    for r in runs: p.append(r)
    return p

def run(t, bold=False, sup=False):
    r = etree.Element(W + 'r')
    if bold or sup:
        rpr = etree.SubElement(r, W + 'rPr')
        if bold: etree.SubElement(rpr, W + 'b')
        if sup: etree.SubElement(rpr, W + 'vertAlign').set(W + 'val', 'superscript')
    tt = etree.SubElement(r, W + 't'); tt.text = t
    tt.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    return r

def set_runs(p, runs):
    for ch in list(p):
        if ch.tag != W + 'pPr': p.remove(ch)
    for r in runs: p.append(r)

# ---- source pieces ----
title = text(skids[0]); author = text(skids[1])
aff = text(skids[2]); corr = text(skids[3]).replace('Correspondence:', '').strip()
assert style(skids[4]) == 'Heading2' and text(skids[4]) == 'Abstract'
abstract_p, keywords_p = skids[5], skids[6]
kw = text(keywords_p).split(':', 1)[1].strip()

# ---- front matter: template paragraphs 0..10 ----
fm = tkids[:11]
assert style(fm[0]) == 'MDPI11articletype' and style(fm[1]) == 'MDPI12title'
set_runs(fm[0], [run('Article')])
set_runs(fm[1], [run(title)])
set_runs(fm[2], [run(author)])
# affiliations: one line, no numbering (single author)
set_runs(fm[4], [run(f'{aff}; {corr}')])
tbody.remove(fm[5]); tbody.remove(fm[6])
set_runs(fm[8], clean_runs(abstract_p))
set_runs(fm[9], [run('Keywords: ', bold=True), run(kw)])

# ---- drop template body (11 .. before final notes paragraph) ----
notes = [e for e in tkids if e.tag == W + 'p' and style(e) == 'MDPI63notes']
sect = tbody.find(W + 'sectPr')
anchor = fm[10]
for e in tkids[11:]:
    if e is sect or e in notes: continue
    tbody.remove(e)

# ---- images: copy media + relationships ----
srels = etree.parse(os.path.join(sd, 'word/_rels/document.xml.rels'))
trels_path = os.path.join(td, 'word/_rels/document.xml.rels')
trels = etree.parse(trels_path)
PR = '{http://schemas.openxmlformats.org/package/2006/relationships}'
rid_map = {}
for rel in srels.getroot():
    if rel.get('Type').endswith('/image'):
        new_id = 'rIdFig' + rel.get('Id')[3:]
        fn = 'paperc_' + os.path.basename(rel.get('Target'))
        shutil.copy(os.path.join(sd, 'word', rel.get('Target')), os.path.join(td, 'word/media', fn))
        e = etree.SubElement(trels.getroot(), PR + 'Relationship')
        e.set('Id', new_id); e.set('Type', rel.get('Type')); e.set('Target', 'media/' + fn)
        rid_map[rel.get('Id')] = new_id
trels.write(trels_path, xml_declaration=True, encoding='UTF-8', standalone=True)

def keep_next(par):
    ppr = par.find(W + 'pPr')
    if ppr is None: ppr = etree.Element(W + 'pPr'); par.insert(0, ppr)
    if ppr.find(W + 'keepNext') is None:
        kn = etree.Element(W + 'keepNext'); ps = ppr.find(W + 'pStyle')
        (ps.addnext(kn) if ps is not None else ppr.insert(0, kn))

PPR_ORDER = ['pStyle','keepNext','keepLines','pageBreakBefore','framePr','widowControl','numPr','suppressLineNumbers',
             'pBdr','shd','tabs','suppressAutoHyphens','kinsoku','wordWrap','overflowPunct','topLinePunct','autoSpaceDE',
             'autoSpaceDN','bidi','adjustRightInd','snapToGrid','spacing','ind','contextualSpacing','mirrorIndents',
             'suppressOverlap','jc','textDirection','textAlignment','textboxTightWrap','outlineLvl','divId','cnfStyle',
             'rPr','sectPr','pPrChange']
def add_ppr(par, name):
    # add an empty paragraph property in schema order
    ppr = par.find(W + 'pPr')
    if ppr is None: ppr = etree.Element(W + 'pPr'); par.insert(0, ppr)
    if ppr.find(W + name) is None: ppr.append(etree.Element(W + name))
    kids = sorted(ppr, key=lambda e: PPR_ORDER.index(e.tag.split('}')[1]) if e.tag.split('}')[1] in PPR_ORDER else len(PPR_ORDER))
    for e in kids: ppr.append(e)

# ---- body mapping ----
body_out = []
prev_math = False
for e in skids[7:]:
    if e.tag == W + 'tbl':
        t = copy.deepcopy(e)
        tblpr = t.find(W + 'tblPr')
        for k in list(tblpr):
            if k.tag in (W + 'tblStyle', W + 'tblBorders'): tblpr.remove(k)
        st = etree.Element(W + 'tblStyle'); st.set(W + 'val', 'MDPI41threelinetable'); tblpr.insert(0, st)
        jc = tblpr.find(W + 'jc')
        if jc is None:
            jc = etree.Element(W + 'jc')
            tw = tblpr.find(W + 'tblW')
            if tw is not None: tw.addnext(jc)
            else: st.addnext(jc)
        jc.set(W + 'val', 'center')
        look = tblpr.find(W + 'tblLook')
        if look is None: look = etree.SubElement(tblpr, W + 'tblLook')
        look.set(W + 'firstRow', '1'); look.set(W + 'val', '04A0')
        for tcb in t.iter(W + 'tcBorders'): tcb.getparent().remove(tcb)
        # full text width (A4 minus 2 x 720 twips), columns scaled in proportion
        FULL = 10466
        cols = t.findall(W + 'tblGrid/' + W + 'gridCol')
        tot = sum(int(c.get(W + 'w')) for c in cols)
        widths = [round(int(c.get(W + 'w')) * FULL / tot) for c in cols]
        for c, wv in zip(cols, widths): c.set(W + 'w', str(wv))
        tw = tblpr.find(W + 'tblW')
        if tw is None: tw = etree.Element(W + 'tblW'); st.addnext(tw)
        tw.set(W + 'w', str(FULL)); tw.set(W + 'type', 'dxa')
        for tr in t.findall(W + 'tr'):
            ci = 0
            for tc in tr.findall(W + 'tc'):
                tcpr = tc.find(W + 'tcPr')
                if tcpr is None: tcpr = etree.Element(W + 'tcPr'); tc.insert(0, tcpr)
                gs = tcpr.find(W + 'gridSpan'); span = int(gs.get(W + 'val')) if gs is not None else 1
                tcw = tcpr.find(W + 'tcW')
                if tcw is None: tcw = etree.Element(W + 'tcW'); tcpr.insert(0, tcw)
                tcw.set(W + 'w', str(sum(widths[ci:ci + span]))); tcw.set(W + 'type', 'dxa'); ci += span
        for p in t.iter(W + 'p'):
            runs = clean_runs(p); keep_jc = p.find(W + 'pPr/' + W + 'jc')
            for ch in list(p): p.remove(ch)
            ppr = etree.SubElement(p, W + 'pPr'); etree.SubElement(ppr, W + 'pStyle').set(W + 'val', 'MDPI42tablebody')
            etree.SubElement(ppr, W + 'suppressAutoHyphens')   # table labels wrap at spaces, never hyphenated
            for r in runs: p.append(r)
            for tt in p.iter(W + 't'):
                if tt.text and 'per 10 y' in tt.text: tt.text = tt.text.replace('per 10 y', 'per 10\u00a0y')
        # pagination: rows never split across pages, and every row except the last is kept
        # with the next, so these short tables stay on one page with their caption
        trs = t.findall(W + 'tr')
        for k, tr in enumerate(trs):
            trpr = tr.find(W + 'trPr')
            if trpr is None:
                trpr = etree.Element(W + 'trPr')
                tcpr0 = tr.find(W + 'tblPrEx')
                (tcpr0.addnext(trpr) if tcpr0 is not None else tr.insert(0, trpr))
            etree.SubElement(trpr, W + 'cantSplit')
            if k < len(trs) - 1:
                for pp in tr.iter(W + 'p'): keep_next(pp)
        # header row bold
        first = t.find(W + 'tr')
        if first is not None:
            trpr = first.find(W + 'trPr')
            if trpr is None: trpr = etree.Element(W + 'trPr'); first.insert(0, trpr)
            etree.SubElement(trpr, W + 'tblHeader')
        body_out.append(t); prev_math = False; continue
    st, tx = style(e), text(e).strip()
    has_draw = e.find('.//' + W + 'drawing') is not None
    has_math = e.find('.//' + M + 'oMath') is not None
    if not tx and not has_draw and not has_math: continue
    runs = clean_runs(e)
    if has_draw:
        p = new_p('MDPI52figure', runs)
        for blip in p.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}blip'):
            blip.set(R + 'embed', rid_map[blip.get(R + 'embed')])
    elif has_math:
        p = new_p('MDPI39equation', runs)
    elif st == 'Heading2':
        p = new_p('MDPI21heading1', runs)
    elif st == 'Heading3':
        p = new_p('MDPI22heading2', runs)
    elif st == 'ListParagraph':
        nid = e.find(W + 'pPr/' + W + 'numPr/' + W + 'numId').get(W + 'val')
        p = new_p({'2': 'MDPI38bullet', '3': 'MDPI37itemize', '4': 'MDPI81references'}[nid], runs)
    elif re.match(r'^Figure \d+\.', tx):
        p = new_p('MDPI51figurecaption', runs)
    elif re.match(r'^Table \d+\.', tx):
        p = new_p('MDPI41tablecaption', runs)
    elif re.match(r'^(Supplementary Materials|Author Contributions|Funding|Institutional Review Board Statement|Informed Consent Statement|Data Availability Statement|Acknowledgments|Conflicts of Interest|Abbreviations):', tx):
        p = new_p('MDPI62backmatter', runs)
    else:
        p = new_p('MDPI32textnoindent' if prev_math else 'MDPI31text', runs)
    if has_draw or re.match(r'^Table \d+\.', tx): keep_next(p)   # figure stays with its caption; table caption with its table
    if re.match(r'^Table \d+\.', tx): add_ppr(p, 'keepLines')       # a table caption is never split across pages
    if 'http' in tx: add_ppr(p, 'suppressAutoHyphens')                # no hyphens inserted into URLs
    body_out.append(p); prev_math = has_math

idx = list(tbody).index(anchor) + 1
for k, e in enumerate(body_out): tbody.insert(idx + k, e)

# The first-page sidebar (academic editor, dates, copyright) is a table positioned
# absolutely on the page (vertAnchor="page"), so Word places it identically whichever
# page-1 paragraph anchors it. LibreOffice instead pushes the paragraphs that follow the
# anchor below the sidebar, leaving page 1 nearly empty. Anchoring it after the line
# under the keywords keeps the Word layout and lets other renderers show the front matter.
sidebar = fm[3]
assert sidebar.tag == W + 'tbl' and sidebar.find('.//' + W + 'tblpPr') is not None
tbody.remove(sidebar)
anchor.addnext(sidebar)

# unique drawing ids
for k, dp in enumerate(tbody.iter('{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}docPr')):
    dp.set('id', str(1000 + k))

tdoc.write(os.path.join(td, 'word/document.xml'), xml_declaration=True, encoding='UTF-8', standalone=True)

# ---- package: template -> document; drop toolbar customizations; png content type ----
ct_path = os.path.join(td, '[Content_Types].xml'); ct = open(ct_path, encoding='utf-8').read()
ct = ct.replace('wordprocessingml.template.main+xml', 'wordprocessingml.document.main+xml')
ct = re.sub(r'<Override PartName="/word/customizations.xml"[^>]*/>', '', ct)
if 'Extension="png"' not in ct:
    ct = ct.replace('<Default ', '<Default Extension="png" ContentType="image/png"/><Default ', 1)
open(ct_path, 'w', encoding='utf-8').write(ct)
rels = open(trels_path, encoding='utf-8').read()
rels = re.sub(r'<Relationship [^>]*Target="customizations.xml"[^>]*/>', '', rels)
open(trels_path, 'w', encoding='utf-8').write(rels)
if os.path.exists(os.path.join(td, 'word/customizations.xml')): os.remove(os.path.join(td, 'word/customizations.xml'))
st_path = os.path.join(td, 'word/settings.xml'); s = open(st_path, encoding='utf-8').read()
s = re.sub(r'<w:attachedTemplate [^>]*/>', '', s); open(st_path, 'w', encoding='utf-8').write(s)
srel_path = os.path.join(td, 'word/_rels/settings.xml.rels')
if os.path.exists(srel_path): os.remove(srel_path)
core = os.path.join(td, 'docProps/core.xml'); c = open(core, encoding='utf-8').read()
c = re.sub(r'<dc:title>.*?</dc:title>|<dc:title/>', f'<dc:title>{title}</dc:title>', c)
c = re.sub(r'<dc:creator>.*?</dc:creator>|<dc:creator/>', f'<dc:creator>{author}</dc:creator>', c)
open(core, 'w', encoding='utf-8').write(c)

with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(td):
        for f in files:
            full = os.path.join(root, f); z.write(full, os.path.relpath(full, td))
print('saved', out, '| paragraphs/tables placed', len(body_out), '| images', len(rid_map))
