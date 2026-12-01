# WHY: Optimize the stated weight-tensor objective from several initializations; no behavior-based scoring is used.
import sys
sys.path.insert(0,'/work')
from decompose import optimize
for seed in [5,19,41]:
    optimize(seed=seed,dimension=64,degree=20,maxiter=1200,tag='tensor_seed'+str(seed))
