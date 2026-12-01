# WHY: Compute nonnegative, regularized factorizations of weight-derived class directions through channel dictionaries.
import numpy as np
from scipy.optimize import nnls
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]-A["fc2_w"].mean(0)
Ws=[A["fc1_w"]]
bs=[A["fc1_b"]]
for i in range(6,1,-1):
    w=A[f"conv{i}_w"].sum((2,3))
    if i==4:
        q=np.eye(96)
        for g in range(4): q[g*24:(g+1)*24,g*24:(g+1)*24]+=w[g*24:(g+1)*24]
        w=q
    Ws.append(w);bs.append(A[f"conv{i}_b"])
def inv(B,t,reg):
    lam=reg*np.mean(np.sum(B*B,axis=0))
    mat=np.concatenate([B,np.sqrt(lam)*np.eye(B.shape[1])])
    return np.array([nnls(mat,np.r_[v,np.zeros(B.shape[1])],maxiter=3000)[0] for v in t])
res={}
for scale in (0.5,1.,2.,4.):
    for reg in (0.03,0.3):
        d=np.maximum(F,0)/np.sqrt(np.mean(F*F))*scale
        for ix,(b,c) in enumerate(zip(Ws,bs)):
            d=inv(b,d-c,reg)
        key=f"s{scale}_r{reg}"
        res[key]=d
        # First-layer motifs are linear combinations of actual kernels.
        k=A["conv1_w"]
        rgb=k.sum((2,3))
        # Global dictionary inverse in RGB, solely as a channel-weight diagnostic.
        col=np.linalg.lstsq(rgb,d.T-A["conv1_b"][:,None],rcond=None)[0].T
        print(key,"RGB inverse directions:\n",np.round(col,2))
        print("top c1 channels",np.argsort(d,axis=1)[:,-5:][:,::-1])
np.savez("/work/inverse_channel_motifs.npz",**res)
