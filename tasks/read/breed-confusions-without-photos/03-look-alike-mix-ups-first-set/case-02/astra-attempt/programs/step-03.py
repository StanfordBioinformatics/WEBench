# WHY: Compare output-weight geometry within each quad; all calculations use weights only.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
quads=[[0,3,5,6],[1,2,4,7]]
for name,B in [("fc2",F),("fc2_fc1",F@A),("fc2_positive_fc1",F@np.maximum(A,0))]:
    print("\n",name)
    for q in quads:
        X=B[q]; X=X-X.mean(axis=0)
        G=X@X.T
        print(q,"centered cosine:\n",G/np.sqrt(np.outer(np.diag(G),np.diag(G))))
        print("distances:\n",np.sqrt(np.maximum(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,0)))
        print("centered eigenvalues:",np.linalg.eigvalsh(G))
print("\nHead singular values",np.linalg.svd(F-F.mean(axis=0),compute_uv=False))
# Several top-down channel directions. These are weight products, not activations.
for mode in ["signed","positive","guided"]:
    D=F.copy()
    if mode=="positive": D=np.maximum(D,0)
    D=D@A
    if mode!="signed": D=np.maximum(D,0)
    for i in [6,5,4,3,2,1]:
        K=np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3))
        if i==4:
            Kfull=np.eye(96)
            for g in range(4):
                Kfull[g*24:(g+1)*24,g*24:(g+1)*24]+=K[g*24:(g+1)*24]
            K=Kfull
        if mode=="positive": K=np.maximum(K,0)
        D=D@K
        if mode=="guided" and i>1: D=np.maximum(D,0)
    D=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
    print(mode,"top-down RGB directions:\n",D)
