# WHY: Compare tied and class-specific inverse-transfer coefficients against
# unchanged convolution weight Grams; all optimization is weight-to-weight.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; M=W["mislabel_matrix"]
Z=np.load("/work/drift_design.npz"); B=Z["B"]; B=B-B.mean(0)
R=np.array([0,5,8,4,9,11]); targets=np.array([3,3,3,10,10,10])
L=(B[targets]-B[R]).T
Lg=np.column_stack([L[:,:3].sum(1),L[:,3:].sum(1)])
Xm=np.column_stack([Lg,np.ones(128)])
tc=np.linalg.lstsq(Xm,A.mean(1),rcond=None)[0]
bc=np.linalg.lstsq(Xm,a,rcond=None)[0]
print("mean coefficients per group",tc,"bias coefficients",bc)
Amean=A-Lg@np.outer(tc[:2],np.ones(128))
Dclasses=np.stack([np.outer(L[:,i],B[R[i]]@Amean) for i in range(6)])
C=W["conv6_w"].reshape(128,-1)
mask=~np.eye(128,dtype=bool)
for label,CC in [("normalized",C/np.linalg.norm(C,axis=1)[:,None]),("raw",C),("channel_centered",C-C.mean(0))]:
    G=CC@CC.T
    def obj(q):
        AA=Amean-np.einsum("i,ijk->jk",q,Dclasses)
        H=AA.T@AA
        k=np.dot(H[mask],G[mask])/np.dot(G[mask],G[mask])
        return np.linalg.norm((H-k*G)[mask])
    rr=minimize(obj,np.full(6,.05),bounds=[(0,.4)]*6,method="L-BFGS-B")
    print("reference",label,"optimum q",rr.x,"error base",obj(np.zeros(6)),"after",rr.fun)
    print("delta norm",np.linalg.norm(np.einsum("i,ijk->jk",rr.x,Dclasses)))
# Pure weight-to-weight prediction for controls after the common-mode correction.
K=np.array([1,2,6,7]); Bout=W["fc2_w"]
for label,AA in [("given",A),("common_2group",Amean)]:
    X=AA-AA.mean(0); u,s,v=np.linalg.svd(X,full_matrices=False)
    best=None
    for lam in np.geomspace(.2,3.2,17):
        H=(u*(s*s/(s*s+lam)))@u.T+np.ones((128,128))/128
        E=(Bout-Bout@H)/(1-np.diag(H))[None,:]
        err=np.sqrt(np.mean(E[K]**2))
        if best is None or err<best[0]:best=(err,lam)
    print(label,"best unaffected weight LOO",best)
np.savez("/work/group_direction_design.npz",L=L,Lg=Lg,tc=tc,bc=bc,Amean=Amean,Dclasses=Dclasses)
