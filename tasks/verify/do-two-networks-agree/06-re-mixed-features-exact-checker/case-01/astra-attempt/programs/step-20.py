# WHY: Optimize the output-difference expression over a high-cap region using
# domain-wide LP bounds followed by MILP, without evaluating a chosen input.
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys, pickle
sys.path.insert(0,'/work')
from region_milp import build, solve
model=build(region_cap=105,fraction=0.995)
result=solve(model,seconds=90,sign=1,threshold=None)
if result.x is not None:
    with open('/work/seed_result.pkl','wb') as f:pickle.dump(result,f)
    with open('/work/seed_model.pkl','wb') as f:pickle.dump(model,f)
