# WHY: Optimize the final padding-aware tensor objective, using only supplied weights and derived statistics.
import numpy as np,sys
sys.path.insert(0,'/work')
from padded_decompose import optimize
z=np.load('/work/robust_full.npz')['z']
optimize(z,tag='padded_final',degree=16,maxiter=1000)
