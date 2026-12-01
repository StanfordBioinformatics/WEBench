# WHY: Use regularized SVD duals of weight matrices to construct alternative
# class motifs and static color summaries without behavioral fitting.
import numpy as np
import sys
sys.path.insert(0,"/work")
from reverse_ops import reverse
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3,suppress=True,linewidth=160)

def dual(A,power,ridge):
    U,s,V=np.linalg.svd(A,full_matrices=False)
    scale=(s*s+ridge*np.median(s*s))**(-power)
    return (U*(s*scale)) @ V

F=W["fc2_w"]-W["fc2_w"].mean(0)
out={}
for power in [.5,1.]:
    D={k:v.copy() for k,v in W.items()}
    D["fc1_w"]=dual(W["fc1_w"],power,.3)
    for i in [1,2,3,5,6]:
        K=W[f"conv{i}_w"]; shape=K.shape
        D[f"conv{i}_w"]=dual(K.reshape(shape[0],-1),power,.3).reshape(shape)
    # The residual block retains its original identity-plus-kernel form.
    for contrast in [False,True]:
        H=np.maximum(F @ D["fc1_w"],0)
        R=reverse(D,H,contrast)
        tag=f"p{power}_c{contrast}"
        for k,v in R.items(): out[f"{tag}_{k}"]=v
        V=gaussian_filter(R["l1"],(0,0,3,3))
        rgb=V[:,:,12:52,12:52].mean((2,3))
        rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)+1e-12
        print(tag,"central RGB directions\n",rgb)
        q=np.maximum(R["l2"],0).mean((2,3))
        q/=np.linalg.norm(q,axis=1,keepdims=True)+1e-12
        print(tag,"first-filter strongest indices",
              np.argsort(q-q.mean(0),axis=1)[:,-5:])
np.savez_compressed("/work/dual_motifs.npz",**out)
