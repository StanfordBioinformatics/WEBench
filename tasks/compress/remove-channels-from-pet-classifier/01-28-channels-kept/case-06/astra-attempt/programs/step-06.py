# WHY: Inspect the algebraic factorization and construct a downstream weight metric; no network evaluations.
import numpy as np
P=np.load("/work/tensor_setup.npz")
T=np.load("/work/tensor_best.npz")
S=np.load("/work/source_weights.npz")
D0=np.load("/work/folded.npz")
X=P["X"];C=T["C"];E=T["E"]
R=np.linalg.solve(X.T,C.T).T
print("R coefficient min/max",R.min(),R.max())
print("R row l1 norms",np.round(np.abs(R).sum(1),3))
print("R row sums",np.round(R.sum(1),3))
print("R negative-mass fractions",np.round((-np.minimum(R,0)).sum(1)/np.abs(R).sum(1),3))
# The metric is an algebraic sum of full two-layer path products and individual paths.
O=np.asarray(S["fc2_w"],float)
OT=O.T@O
H=OT+np.diag(np.diag(OT))
H/=np.trace(H)/128
e,v=np.linalg.eigh(H)
L=(np.sqrt(e)[:,None]*v.T)
print("downstream metric eigenvalues min/median/max",e.min(),np.median(e),e.max())
np.savez("/work/downstream_metric.npz",L=L,H=H)
# Weight-tensor residual by degree, using contractions rather than materializing tensors.
import sys
sys.path.insert(0,"/work")
from tensor_factor import coeff
qs,_=coeff(P["t"]);qc,_=coeff(T["t"])
G=X@X.T;Pst=X@C.T;Q=C@C.T
for m in range(1,7):
    Ds=P["D"]*qs[m-1][None,:]
    Ec=E*qc[m-1][None,:]
    base=np.sum((Ds.T@Ds)*G**m)
    err=base-2*np.sum((Ds.T@Ec)*Pst**m)+np.sum((Ec.T@Ec)*Q**m)
    print("degree",m,"tensor energy",base,"error",err,"relative",err/base)
