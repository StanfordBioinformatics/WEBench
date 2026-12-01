# WHY: Test existing covariance-based candidates (cand_*) to find best K_A/K_B split.
# We'll execute multiple networks in one pass to save passes.
# List the cand files:
import os
cand_files = [f for f in os.listdir('/work') if f.startswith('cand_') and f.endswith('.npz')]
print(cand_files)
