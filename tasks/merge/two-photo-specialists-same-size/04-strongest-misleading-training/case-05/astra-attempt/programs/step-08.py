# WHY: Analyze tentative affine-path matrices and their compression costs using only weights.
import numpy as np
d=np.load("/work/weight_diagnostics.npz")
cl=np.load("/work/update_clusters.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    # Coherent fc1 update cluster, and the distinctly shifted conv6 group.
    labels=cl[p+"_fc1_k6"]
    lc=max(set(labels),key=lambda k:sum(labels==k))
    L1=np.where(labels==lc)[0]
    L6=np.where(d[p+"_coeff"]<(-.85 if p=="A" else -.85))[0]
    F=W[p+"_fc1_w"]; O=W[p+"_fc2_w"]-W[p+"_fc2_w"].mean(0)
    C=W[p+"_conv6_w"].reshape(128,-1)
    N1=np.setdiff1d(np.arange(128),L1)
    K=O[:,L1]@F[L1]
    print("\n",p,"L6",len(L6),"L1",len(L1))
    print("output map full norm",np.linalg.norm(O@F),
          "affine map norm",np.linalg.norm(K),"other map norm",np.linalg.norm(O[:,N1]@F[N1]))
    print("affine map spectrum",np.linalg.svd(K,compute_uv=False))
    for name,x in [("linear conv6",C[L6]),("linear fc1",F[L1]),
                   ("linear fc1 on linear conv6",F[np.ix_(L1,L6)]),
                   ("conv6 linear to fc1",F[:,L6]@C[L6])]:
        s=np.linalg.svd(x,compute_uv=False)
        print(name,"shape",x.shape,"spectrum",s[:20],"tailnorm",np.linalg.norm(s[20:]))
    fn=np.linalg.norm(F,axis=1)
    score=np.linalg.norm(O,axis=0)*fn
    print("Non-cluster fc1 units ranked by weight path norm:")
    print([(int(i),round(score[i],3),round(d[p+"_df"][i],3)) for i in N1[np.argsort(score[N1])]])
    # Inspect constant-mode cancellation in the output classifier.
    print("O sum over affine units",O[:,L1].sum(1))
    print("O affine column norms range",np.quantile(np.linalg.norm(O[:,L1],axis=0),[0,.25,.5,.75,1]))
