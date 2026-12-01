# WHY: Resolve the scale and sign of a possible rank-one first-layer edit using
# weight projections and the unchanged trunk Gram matrix, not network behavior.
import numpy as np
from scipy.optimize import minimize_scalar
np.set_printoptions(precision=6,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; D=Z["D"]; Dmean=Z["Dmean"]
l=Dmean[:,0]
C=W["conv6_w"].reshape(128,-1); C=C/np.linalg.norm(C,axis=1)[:,None]
G=C@C.T; mask=~np.eye(128,dtype=bool)
tmean=np.dot(l,A.mean(1))/np.dot(l,l)
tbias=np.dot(l,a)/np.dot(l,l)
print("left norm",np.linalg.norm(l),"Amean norm",np.linalg.norm(A.mean(1)),
      "mean coefficient",tmean,"bias coefficient",tbias)
print("cosine Amean and l",np.dot(l,A.mean(1))/np.linalg.norm(l)/np.linalg.norm(A.mean(1)))
print("cosine bias and l",np.dot(l,a)/np.linalg.norm(l)/np.linalg.norm(a))
def stats(AA):
    H=AA.T@AA
    k=np.sum(H[mask]*G[mask])/np.sum(G[mask]**2)
    e=np.linalg.norm((H-k*G)[mask])
    return [e,k,np.corrcoef(H[mask],G[mask])[0,1],np.linalg.norm(AA.mean(1))]
for t in np.linspace(-.02,.10,13):
    print("t",round(t,3),stats(A-t*Dmean))
# Compare the uncorrected-output and drift-corrected-output left directions.
for name,BB in [("original",B),("corrected",Br)]:
    BB=BB-BB.mean(0)
    L=BB.T@(M.T-np.eye(12))@np.ones(12)
    DD=np.outer(L,np.ones(128))
    print(name,"Lnorm",np.linalg.norm(L),
          "mean t",np.dot(L,A.mean(1))/np.dot(L,L),"bias t",np.dot(L,a)/np.dot(L,L))
    for t in [0,.01,.02,.03,.04,.05]:
        print(t,stats(A-t*DD))
# Weight-only ridge regression of the biases and row means on the two merge directions.
Dg=np.column_stack([Br[3]-Br[[0,5,8]].mean(0),Br[10]-Br[[4,9,11]].mean(0)])
for label,y in [("bias",a),("rowmean",A.mean(1))]:
    X=np.column_stack([Dg,np.ones(128)])
    co=np.linalg.lstsq(X,y,rcond=None)[0]
    print(label,"two-direction coefficients",co,"residual std",np.std(y-X@co))
