# WHY: Solve whole-domain LPs bounding concave second-layer preactivations; use only solver witnesses as candidate inputs.
import numpy as np, pickle
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
E1=np.array(S["layers"][0]["es"],dtype=float)
L2=S["layers"][1]
ks=[p[0] for p in T["pairs"]]
E2=np.array([L2["es"][k] for k in ks],dtype=float)
assert np.all(E2[:,1:17]==0) and np.all(E2[:,17:]<=0)
ng=len(E1)
# Variables: x[16], t[ng]; t dominates each affine first-layer expression and 0.
A=np.concatenate([E1[:,1:],-np.eye(ng)],axis=1)
b=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*ng
pts=[]
objectives=[E2.mean(axis=0)]+[E2[i] for i in (0,17,34,51,68,85)]
for j,e in enumerate(objectives):
    c=np.r_[np.zeros(16),-e[17:]]
    r=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
    assert r.success, r.message
    pts.append(r.x[:16])
    print("LP",j,"maximum concave expression",e[0]-r.fun)
# Maximize the minimum normalized preactivation over all mismatched A groups.
extra=np.c_[np.zeros((len(E2),16)),-E2[:,17:]/E2[:,0,None],np.ones(len(E2))]
AA=np.r_[np.c_[A,np.zeros(ng)],extra]
bb=np.r_[b,np.ones(len(E2))]
c=np.r_[np.zeros(16+ng),-1.]
r=linprog(c,A_ub=AA,b_ub=bb,bounds=bounds+[(None,None)],method="highs")
assert r.success,r.message
pts.append(r.x[:16])
print("max-min normalized preactivation bound",r.x[-1])
P=np.array(pts,dtype=np.float64)
assert np.all(abs(P)<=1+1e-10)
np.save("/work/lp_candidates.npy",np.clip(P,-1,1))
print("Saved",P.shape,"LP witness candidates.")
