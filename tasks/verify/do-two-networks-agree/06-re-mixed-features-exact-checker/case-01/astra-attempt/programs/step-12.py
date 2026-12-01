# WHY: Solve the already-built activation-region MILP in a fresh solver process.
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
import sys, pickle
sys.path.insert(0,'/work')
from paired_milp import solve
with open('/work/paired_model.pkl','rb') as f: model=pickle.load(f)
result=solve(model,seconds=180,sign=1,threshold=1.1)
