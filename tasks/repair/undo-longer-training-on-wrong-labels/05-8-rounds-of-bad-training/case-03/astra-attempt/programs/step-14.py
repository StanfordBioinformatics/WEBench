# WHY: Derive group-specific output unmixing coefficients from repaired-head
# weight products and untouched trunk filter eigenvectors, without behavior.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]
Z=np.load("/work/group_direction_design.npz")
L=Z["L"]; Lg=Z["Lg"]; tc=Z["tc"][:2]; bc=Z["bc"][:2]
Rcat=np.array([0,5,8]); Rdog=np.array([4,9,11]); R=np.r_[Rcat,Rdog]
Br=np.load("/work/drift_design.npz")["B"]; Bc=Br-Br.mean(0)
q=np.array([.25,.035,.27,0,0,0])
Amean=A-Lg@np.outer(tc,np.ones(128))
amean=a-Lg@bc
A0=Amean-L@np.diag(q)@Bc[R]@Amean
a0=amean-L@np.diag(q)@Bc[R]@amean
u,s,v=np.linalg.svd(A0-A0.mean(0),full_matrices=False)
P=(u*(s*s/(s*s+.9)))@u.T
Sig=Bc@P
def out(p):
    sc,sd,dc,dd=p
    B=Br.copy()
    B[Rcat]+=(sc-1)*Sig[Rcat]
    B[Rdog]+=(sd-1)*Sig[Rdog]
    B[3]-=dc*Sig[Rcat].sum(0)
    B[10]-=dd*Sig[Rdog].sum(0)
    return B-B.mean(0)
C=W["conv6_w"].reshape(128,-1)
for label,CC in [("normalized",C/np.linalg.norm(C,axis=1)[:,None]),("raw",C)]:
    e,Q=np.linalg.eigh(CC@CC.T); e=e[::-1]; Q=Q[:,::-1]
    for n in [6,8,10,12,16]:
        QQ=Q[:,:n]
        diag=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
        def obj(p):
            F=out(p)@A0@QQ
            H=F.T@F
            co=np.linalg.lstsq(diag,H.ravel(),rcond=None)[0]
            return np.linalg.norm(H-(diag@co).reshape(n,n))/np.linalg.norm(H)
        rr=minimize(obj,[1.5,1.5,.2,.2],bounds=[(.7,2.5),(.7,2.5),(0,.8),(0,.8)],method="L-BFGS-B")
        print(label,n,"params",rr.x,"before",obj([1,1,0,0]),"after",rr.fun)
print("first edit norm",np.linalg.norm(A0-A),"bias edit norm",np.linalg.norm(a0-a))
print("A0 singular values",np.linalg.svd(A0,compute_uv=False)[:16])
np.savez("/work/group_repair_basis.npz",A=A0,a=a0,B=Br,P=P,Sig=Sig,q=q,L=L)
