# WHY: Diagnose faults using weight-only path kernels, including positive/negative connection structure.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
z=np.load("/work/source_weights.npz"); A=z["W1"]; B=z["W2"]; C=z["W3"]
C=C-C.mean(axis=0,keepdims=True)
Bp=np.maximum(B,0); Bn=np.minimum(B,0)
features={}
for alpha in [0,.25,.5,1,2,4]:
    features["C_Bpos_neg"+str(alpha)]=(C@(Bp+alpha*Bn)).T
for power in [0,1,2,4]:
    features["B_Cnorm"+str(power)]=(np.linalg.norm(C,axis=0)[:,None]**power*B).T
for power in [1,2,3]:
    features["C_Bsignedpow"+str(power)]=(C@(np.sign(B)*abs(B)**power)).T
norms=np.linalg.norm(B,axis=1)
cosB=B@B.T/np.outer(norms,norms)
P=.25+np.arcsin(np.clip(cosB,-1,1))/(2*np.pi)
Kpath=B.T@((C.T@C)*P)@B
kernels={name:F@F.T for name,F in features.items()}
kernels["random_gate_path"]=Kpath
bads=list(combinations(range(12),3)); ij=np.triu_indices(9,1)
rankscore={bad:0. for bad in bads}
for sig in [0,1,2]:
    X=gaussian_filter(A.reshape(12,28,28),(0,sig,sig)).reshape(12,-1) if sig else A.copy()
    X-=X.mean(axis=1,keepdims=True)
    G=X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
    for name,K in kernels.items():
        H=K/np.sqrt(np.outer(np.diag(K),np.diag(K)))
        vals=[]
        for bad in bads:
            good=[j for j in range(12) if j not in bad]
            f=G[np.ix_(good,good)][ij];h=H[np.ix_(good,good)][ij]
            vals.append((float(np.corrcoef(f,h)[0,1]),bad))
        vals.sort(reverse=True)
        for r,(v,bad) in enumerate(vals[:10]):rankscore[bad]+=(10-r)/10
        print(sig,name,[(round(v,3),bad) for v,bad in vals[:3]])
print("Aggregated",sorted(rankscore.items(),key=lambda t:t[1],reverse=True)[:25])
np.savez("/work/path_kernels.npz",**kernels)
