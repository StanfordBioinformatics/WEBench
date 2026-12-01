# WHY: Refine the algebraic factorization under the stated multi-metric coefficient objective.
import numpy as np,sys
sys.path.insert(0,'/work')
from robust_decompose import optimize
for seed in [19,5]:
    z=np.load('/work/tensor_seed'+str(seed)+'.npz')['z']
    optimize(z,tag='robust_seed'+str(seed),maxiter=1400)
