# WHY: Measure label-group mixing in original and drift-corrected weight matrices.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
Br=np.load("/work/weight_diagnostics.npz")["B_balanced"]
groups=[[9,0,5,6],[3,4,8,11]]
for name,T in [("original",B),("drift-corrected",Br)]:
    print("\n",name)
    for desc,C in [("row correlations",np.corrcoef(T)),
                   ("class-centered cosines",(lambda Z: Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1)))(T-T.mean(0))),
                   ("linear weight-product correlations",np.corrcoef(T@A))]:
        print(desc)
        for group in groups:
            K=C[np.ix_(group,group)]
            print(group,"\n",K, "target average", K[0,1:].mean(),
                  "victim average", (K[1,2]+K[1,3]+K[2,3])/3)
    C=T-T.mean(0)
    F=C@A
    print("class-centered product row sums:",F.sum(1))
    print("top output singular values:",np.linalg.svd(C,compute_uv=False))
