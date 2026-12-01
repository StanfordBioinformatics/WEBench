# WHY: Evaluate robustness of the first-layer Gram correction and derive
# signal-only output unmixing from weight products with the unchanged trunk.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; B=W["fc2_w"]; a=W["fc1_b"]; C=W["conv6_w"].reshape(128,-1)
Z=np.load("/work/drift_design.npz"); Br=Z["B"]; br=Z["b"]; l=Z["Dmean"][:,0]
Bc=Br-Br.mean(0); M=W["mislabel_matrix"]; D0=Bc.T@(M.T-np.eye(12))@Bc
R=np.array([0,4,5,8,9,11]); T=np.array([3,10])
mask=~np.eye(128,dtype=bool)
def first(p):
    aa=A-p[0]*np.outer(l,np.ones(128))
    return aa-p[1]*D0@aa
Cs={"normalized":C/np.linalg.norm(C,axis=1)[:,None],
    "raw":C,
    "filter_centered":C-C.mean(1,keepdims=True),
    "channel_centered":C-C.mean(0,keepdims=True)}
for name,CC in Cs.items():
    GG=CC@CC.T
    def obj(p):
        H=first(p).T@first(p)
        k=np.dot(H[mask],GG[mask])/np.dot(GG[mask],GG[mask])
        return np.linalg.norm((H-k*GG)[mask])
    rr=minimize(obj,[.05,.06],bounds=[(0,.12),(0,.5)],method="Nelder-Mead")
    print("first reference",name,"optimum",rr.x,"before",obj([0,0]),"after",rr.fun)
# Use a mildly shrunk first-layer correction for this structural comparison.
A0=first([.05,.05])
X=A0-A0.mean(0)
u,s,v=np.linalg.svd(X,full_matrices=False)
P=(u*(s*s/(s*s+.8)))@u.T
Sig=Bc@P
def output(p):
    scale,demix=p
    O=Br.copy()
    O[R]+=(scale-1)*Sig[R]
    O[3]-=demix*Sig[[0,5,8]].sum(0)
    O[10]-=demix*Sig[[4,9,11]].sum(0)
    return O-O.mean(0)
Cn=Cs["normalized"]; G=Cn@Cn.T
e,Q=np.linalg.eigh(G); e=e[::-1]; Q=Q[:,::-1]
for n in [6,8,10,12,16]:
    QQ=Q[:,:n]
    diag=np.stack([np.diag(e[:n]**2).ravel(),np.diag(e[:n]).ravel(),np.eye(n).ravel()],axis=1)
    def cm(p):
        F=output(p)@A0@QQ; H=F.T@F
        co=np.linalg.lstsq(diag,H.ravel(),rcond=None)[0]
        return np.linalg.norm(H-(diag@co).reshape(n,n))/np.linalg.norm(H)
    rr=minimize(cm,[1.5,.3],bounds=[(.7,2.5),(0,.7)],method="Nelder-Mead")
    print("signal-only trunkpath dimension",n,"optimum",rr.x,"before",cm([1,0]),"after",rr.fun)
# Show only weight norms for representative analytic settings.
for p in [[1,0],[1.25,.12],[1.5,.25],[1.7,.35]]:
    O=output(p)
    print("output setting",p,"row norms",np.linalg.norm(O,axis=1),"path norms",np.linalg.norm(O@A0,axis=1))
np.savez("/work/signal_design.npz",A=A0,l=l,D0=D0,P=P,Sig=Sig,B=Br,b=br)
