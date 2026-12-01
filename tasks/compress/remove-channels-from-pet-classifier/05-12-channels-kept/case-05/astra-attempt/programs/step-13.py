# WHY: Diagnose weight-tensor trace errors and parameter conditioning without behavioral evaluation.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
from bias_opt import BiasProblem,coefficients
prob=BiasProblem("/work/tensor_problem_bn.npz")
name=open("/work/best_bn_name.txt").read()
sol=np.load(f"/work/bn_{name}.npz")
R=sol["R"];t=sol["t"];P=sol["P"]
L=np.load("/work/deeper_metric.npz")["sqrtout"]
Pw=L@P
cc=coefficients(t,prob.degree)[0]
SC=prob.HE@R.T
CC=np.matmul(np.matmul(R,prob.E),R.T)
SS=prob.HE@prob.U.T
for j in range(prob.degree):
    d=j+1
    cs=prob.cs[j]
    Kss=cs[:,None]*cs[None,:]*np.mean(SS**d,axis=0)
    Ksc=cs[:,None]*cc[j,None,:]*np.mean(SC**d,axis=0)
    Kcc=cc[j,:,None]*cc[j,None,:]*np.mean(CC**d,axis=0)
    target=np.sum((prob.Target.T@prob.Target)*Kss)
    error=target+np.sum((Pw.T@Pw)*Kcc)-2*np.sum((prob.Target.T@Pw)*Ksc)
    print("order",d,"target",target,"error",error,"fraction of total",error/prob.const)
    if d%2==0:
        a=prob.Target@cs
        b=Pw@cc[j]
        print("  trace source norm",np.linalg.norm(a),"trace residual",np.linalg.norm(a-b),
              "cosine",a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
K=R@prob.H@np.load("/work/folded.npz")["K"].reshape(128,-1)
print("physical filter norms",np.round(np.linalg.norm(K,axis=1),3))
print("outgoing column norms",np.round(np.linalg.norm(P,axis=0),3))
print("condition of candidate tensor Gram",np.linalg.cond(sol["Kcc"]))
