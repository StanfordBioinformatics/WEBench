# WHY: Evaluate all covariance-based candidates (cand_*) on inputs.npy (training batch) and inputs2.npy (validation batch)
import numpy as np

# We need to run the candidates. Let's execute them.
# But first, let's see which files exist.
import os
for f in os.listdir('/work'):
    if f.startswith('cand_') and f.endswith('.npz'):
        print(f)
