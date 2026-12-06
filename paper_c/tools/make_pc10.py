"""Builds notebooks/pc10_c_fives_m3_cpu.ipynb (experiment C completion; cell sources in tools/pc10_cells/).
AutoMorph's own M3 code (commit 9a953e5, unmodified scripts) on BOTH the AutoMorph vessel map (PC03 raw_binary) and the aligned FIVES manual
mask, with identical injection: nearest resize to 912 (resize_binary), AutoMorph's disc map for both, AutoMorph filter_frag code
(remove_small_objects 30, skeletonize), empty A/V placeholders, AutoMorph optic_disc_centre, both whole-image M3 scripts.
Then: precision/IoU, NaN/zero-Dice inspection, pre-registered RPS-spread check, Bland-Altman, error regressions on RPS, L*, proj_E
adjusted for category (image bootstrap 2,000, seed 11), Spearman, M1-reject exclusion, errors in BRSET m_rep units."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; C = ROOT/'tools'/'pc10_cells'
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# PC10 - Paper C experiment C: AutoMorph M3 on AutoMorph and manual FIVES maps + experiment-C analysis (CPU)\nInputs: FIVES (nikitamanaenkov/fundus-image-dataset-for-vessel-segmentation, CC BY 4.0), pc03-fives-gpu output, pc01-pilot-gpu output."}]
for f in ['pc10_c1.py', 'pc10_c2.py', 'pc10_c3.py']: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (C/f).read_text()})
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc10_c_fives_m3_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
