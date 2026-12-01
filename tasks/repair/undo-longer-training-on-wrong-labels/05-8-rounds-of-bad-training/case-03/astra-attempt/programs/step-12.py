# WHY: Check consistency of candidate low-rank reversal directions under
# analytically specified output contrast corrections, using weight Gram errors.
import numpy as np
from scipy.optimize import minimize
np.set_printoptions(precision=5,suppress=True,linewidth=190)
A=W["fc1_w"]; a=W["fc1_b"]; M=W["mislabel_matrix"]
Z=np.load("/work/signal_design.npz"); Br=Z["B"]; P=Z["P"]
R=np.array([0,4,5,8,9,11]); K=np.array([1,2,6,7])
C=W["conv6_w"].reshape(128,-1); C=C/np.linalg.norm(C,axis=1)[:,None]
G=C@C.T; mask=~np.eye(128,dtype=bool)
Bc=Br-Br.mean(0)
for scale,demix in [(1,0),(1.25,.12),(1.5,.25),(1.6,.25)]:
    B0=Br.copy()
    Sig=Bc@P
    B0[R]+=(scale-1)*Sig[R]
    B0[3]-=demix*Sig[[0,5,8]].sum(0)
    B0[10]-=demix*Sig[[4,9,11]].sum(0)
    BB=B0-B0.mean(0)
    l=BB.T@(M.T-np.eye(12))@np.ones(12)
    DD=BB.T@(M.T-np.eye(12))@BB
    def make(p):
        AA=A-p[0]*np.outer(l,np.ones(128))
        return AA-p[1]*DD@AA
    def obj(p):
        AA=make(p); H=AA.T@AA
        c=np.dot(H[mask],G[mask])/np.dot(G[mask],G[mask])
        return np.linalg.norm((H-c*G)[mask])
    rr=minimize(obj,[.05,.05],bounds=[(0,.15),(0,.5)],method="Nelder-Mead")
    print("setting",scale,demix,"Lnorm",np.linalg.norm(l),
          "mean cosine",np.dot(l,A.mean(1))/np.linalg.norm(l)/np.linalg.norm(A.mean(1)),
          "bias scale",np.dot(l,a)/np.dot(l,l),"optimum",rr.x,"error",rr.fun,
          "editnorm",np.linalg.norm(make(rr.x)-A))
