"""Builds notebooks/pc10b_c_m1_fix_cpu.ipynb: fixes the PC10 M1-exclusion sensitivity analysis (grade matching on file stem). Cell source: tools/pc10b_cells/pc10b_c1.py."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
cells = [{"cell_type": "markdown", "metadata": {}, "source": "# PC10b - Paper C experiment C: M1-exclusion sensitivity analysis (fix of PC10)\nInputs: pc10-c-fives-m3-cpu output, pc03-fives-gpu output."},
         {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": (ROOT/'tools'/'pc10b_cells'/'pc10b_c1.py').read_text()}]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT/'notebooks'/'pc10b_c_m1_fix_cpu.ipynb').write_text(json.dumps(nb, indent=1)); print('written')
