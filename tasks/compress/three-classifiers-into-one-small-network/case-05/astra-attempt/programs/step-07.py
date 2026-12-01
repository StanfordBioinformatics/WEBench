# WHY: Inspect coefficient norms and contraction gains without running either network.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys
sys.path.insert(0,"/work")
import numpy as np
import build_compression as B
z=np.load("/work/answer.npz")
for l in range(1,5):
    w=z[f"c{l}_w"]; b=z[f"c{l}_b"]
    print("candidate layer",l,"row-norm quantiles",
          np.round(np.quantile(np.linalg.norm(w.reshape(len(w),-1),axis=1),[0,.1,.5,.9,1]),3),
          "bias quantiles",np.round(np.quantile(b,[0,.1,.5,.9,1]),3))
print("fc row norms",np.round(np.linalg.norm(z["fc_w"],axis=1),3))
print("fc bias",np.round(z["fc_b"],3))
for j in range(3):
    K,b,mu6,H,hb,tn,R=B.tail(j)
    mu3=B.G[f"m{j}_before4"]
    C=B.compact_kernel(K)*mu3[None,:,None,None]
    cn=np.linalg.norm(C.reshape(128,-1),axis=1)
    print("member",j,"terminal/composite norm ratio",
          np.round(np.quantile(tn/cn,[0,.1,.5,.9,1]),3))
    print("head row-sum coefficients",np.round(H.sum(1),3),
          "folded head bias",np.round(hb,3))
    for l in [4,5,6]:
        if l==4: M=R.sum((2,3))
        else: M=B.get(j,f"conv{l}_w").sum((2,3))
        s=np.linalg.svd(M,compute_uv=False)
        print("spatial-sum matrix",l,"top singular values",np.round(s[:5],3))
