"""
Module 4 runs on the simulator, the log artifacts and the trained agents of Modules 1-3.
Importing this module puts Modules 2-3/RIMS_DRL-main on the import path and makes it the
working directory, so their relative paths (Module 1/artifacts, tmp_loan_training) resolve
unchanged. Module 4's own outputs go to ART (Module 4/artifacts).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RIMS = os.path.normpath(os.path.join(HERE, '..', 'Modules 2-3', 'RIMS_DRL-main'))
ART = os.path.join(HERE, 'artifacts')
for p in (HERE, RIMS):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(RIMS)
