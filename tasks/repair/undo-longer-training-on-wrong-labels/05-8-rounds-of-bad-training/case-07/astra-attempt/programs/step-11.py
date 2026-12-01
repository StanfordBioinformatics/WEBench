# WHY: Fit only Gram matrices of weights to assess selective contrast restoration; no examples, activations, outputs, or scores are used.
import numpy as np
from scipy.optimize import minimize
W=np.load("/work/source_weights.npz"); G=np.load("/work/geometric_components.npz"); S=np.load("/work/posterior_shifts.npz")
A=W["fc1_w"]; B=S["B0"]; U=G["U"]; Z=G["Z"]; k=float(G["k"])
C=W["conv6_w"].reshape(128,-1)
sc=np.linalg.svd(C,compute_uv=False)
P=np.eye(12)-np.ones((12,12))/12
Ps=[]
for grp,rec in [([0,5,6,9],9),([3,4,8,11],3)]:
    v=np.zeros(12); v[grp]=-1; v[rec]=3; v/=np.linalg.norm(v)
    Pr=np.outer(v,v)
    Pg=np.zeros((12,12)); Pg[np.ix_(grp,grp)]=np.eye(4)-np.ones((4,4))/4
    Ps.extend([Pr,Pg-Pr])
R=np.diag(np.sqrt(k)*sc[:12])
uz,_,vz=np.linalg.svd(Z@R,full_matrices=False)
Zfull=uz@vz@R
np.set_printoptions(precision=4,suppress=True)
for afrac in [0,0.5,1]:
    An=A+afrac*(Zfull-Z)@U.T
    D=P@B@An@U
    for noise in [0.0,0.4,0.7]:
        K=np.diag(np.maximum(sc[:12]**2-noise,0.1))
        def obj(logx):
            x=np.exp(logx)
            L=np.eye(12)+sum((x[i]-1)*Ps[i] for i in range(4))
            E=L@D; H=E.T@E
            scale=np.sum(H*K)/np.sum(K*K)
            return np.sum((H-scale*K)**2)/np.sum(H*H)
        fit=minimize(obj,np.zeros(4),method="L-BFGS-B",bounds=[(np.log(.4),np.log(4))]*4)
        print("A fraction",afrac,"trunk noise",noise,"initial mismatch",obj(np.zeros(4)),
              "fitted mismatch",fit.fun,"multipliers cat(rec,other),dog(rec,other)",np.exp(fit.x))
# Record projectors; no candidate has been evaluated.
np.savez("/work/contrast_projectors.npz", Ps=np.array(Ps),Zfull=Zfull)
