# WHY: Decompose the existing weight-only objective into tensor-order errors.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from tensor_opt import Problem
prob=Problem()
seed=int(open("/work/best_tensor_seed.txt").read())
sol=np.load(f"/work/tensor_seed{seed}.npz")
R=sol["R"]; P=sol["P"]*prob.outscale[:,None]
SC=prob.HE@R.T
CC=np.matmul(np.matmul(R,prob.E),R.T)
SS=np.matmul(prob.HE,prob.U.T)
for p,c in zip(prob.powers,prob.coeff):
    Kss=np.mean(SS**int(p),axis=0)
    Ksc=np.mean(SC**int(p),axis=0)
    Kcc=np.mean(CC**int(p),axis=0)
    target=np.sum((prob.Target.T@prob.Target)*Kss)
    error=target+np.sum((P.T@P)*Kcc)-2*np.sum((prob.Target.T@P)*Ksc)
    print("order",p,"target norm",target,"relative error",error/target,
          "weighted contribution",c*error/prob.const)
print("candidate pairwise direction cosines",
      np.round(R@R.T,2))
print("candidate outgoing norms",np.linalg.norm(sol["P"],axis=0))
