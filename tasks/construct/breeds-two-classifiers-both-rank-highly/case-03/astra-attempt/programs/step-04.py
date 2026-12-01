# WHY: Analyze spatial modes and channel similarities directly from convolution and classifier weights.
import numpy as np
D=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=140)
for p in ["t2_b1","t2_b2","t2_b3","t2_b4"]:
    w=D[p+"_w"].copy()
    if p=="t2_b4":
        w[np.arange(96),np.arange(96),1,1]+=1
    for mode,M in [("full",w.reshape(w.shape[0],-1)),
                   ("sum",w.sum((2,3))),
                   ("center",w[:,:,w.shape[2]//2,w.shape[3]//2])]:
        G=M@M.T; norms=np.sqrt(np.diag(G))
        C=G/np.maximum(np.outer(norms,norms),1e-20)
        np.fill_diagonal(C,-1)
        s=np.linalg.svd(M,compute_uv=False)
        print(p,mode, "neighbor cos median/max",np.median(C.max(1)), C.max(),
              "rank16 energy",np.sum(s[:16]**2)/np.sum(s**2))
    print("spatial constant fraction",np.linalg.norm(w.sum((2,3)))**2/(w.shape[2]*w.shape[3]*np.linalg.norm(w)**2))
F=D["t2_fc_w"]
print("mean weights class sums",F[:,:96].sum(1))
print("max weights class sums",F[:,96:].sum(1))
for i in range(10):
    a=F[i,:96]+3*F[i,96:]
    print("class",i,"strongest residual channels",np.argsort(-np.abs(a))[:12])
print("First-layer spatial sums\n",D["t2_b1_w"].sum((2,3)))
