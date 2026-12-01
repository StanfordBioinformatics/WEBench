# WHY: Improve the inverse-camera weight design with exact constant-preservation constraints for every conv1 padding pattern.
# Equal-norm projection uses only convolution coefficients and the previously stated analytic operator metric.
import numpy as np
from scipy.linalg import solve
d=np.load("/work/source_weights.npz")
m=np.load("/work/operator_metric.npz")
S=np.load("/work/stage1_design.npz")["S"]
G,T,U=m["G"],m["T"],m["U"]
K=d["conv1_w"].reshape(32,3,15)
# Disjoint spatial blocks span all masks arising from conv1 zero padding at its sampled positions.
ymasks=[np.array([1.,0,0]),np.array([0.,1,1])]
xmasks=[np.array([1.,1,0,0,0]),np.array([0.,0,1,1,0]),np.array([0.,0,0,0,1])]
A=np.array([np.outer(y,x).ravel() for y in ymasks for x in xmasks])
GiAT=solve(G,A.T,assume_a="pos")
P=GiAT@solve(A@GiAT,A,assume_a="pos")
R0=solve(G,T,assume_a="pos")
R=R0+GiAT@solve(A@GiAT,A-A@R0,assume_a="pos")
base=K@P.T
H=K@(R-P).T
def en(X,M,Y=None):
    if Y is None:Y=X
    return np.einsum("oci,cd,ij,odj->o",X,S,M,Y,optimize=True)
E0=en(K,U); EB=en(base,G); EH=en(H,G)
assert np.all(E0>EB)
gain=np.sqrt((E0-EB)/EH)
V=base+gain[:,None,None]*H
raw=base+H
print("constraint rank:",np.linalg.matrix_rank(A))
print("remaining-direction norm gains:",np.round(gain,3))
print("constraint maximum error:",np.max(np.abs(V@A.T-K@A.T)))
print("total-norm maximum relative error:",np.max(np.abs(en(V,G)/E0-1)))
for tag,X in [("constrained",raw),("constrained_norm",V)]:
    E=en(X,G)+E0-2*en(X,T,K)
    print(tag,"relative coefficient/operator error:",np.sqrt(E.sum()/E0.sum()),
          "weight max:",np.abs(X).max(),"weight norm ratio:",np.linalg.norm(X)/np.linalg.norm(K))
    out={k:d[k].astype(np.float64) for k in d.files if k!="cam_blur"}
    out["conv1_w"]=X.reshape(32,3,3,5)
    np.savez("/work/stage1_"+tag+".npz",**out)
np.savez("/work/constrained_design.npz",A=A,P=P,R=R,gain=gain)
