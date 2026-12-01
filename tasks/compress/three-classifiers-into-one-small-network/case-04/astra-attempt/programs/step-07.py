# WHY: Construct complete fixed-shape candidates from weight products and verify a tensor identity.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from weight_compress import finish_candidate
A=np.load("/work/source_weights.npz")
for tag in ["ens","single0","single1","single2"]:
    print("\nCANDIDATE",tag,flush=True)
    E=np.load(f"/work/early_{tag}.npz")
    finish_candidate(A,E,tag)
