# WHY: Regress FC2 weights on low-rank FC1 weight structure, not on activations or behavior, to check residual row offsets.
import numpy as np
d=np.load("/work/head.npz")
V,U=d["fc2_w"],d["fc1_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for mode in ["raw_fc1","input_centered_fc1"]:
    A=U.copy()
    if mode=="input_centered_fc1":
        A-=A.mean(1,keepdims=True)
    L,s,R=np.linalg.svd(A,full_matrices=False)
    print("\n",mode)
    for k in [4,6,8,10,12,16,24,32]:
        X=np.column_stack([np.ones(128),L[:,:k]])
        C=np.linalg.lstsq(X,V.T,rcond=None)[0]
        residual=V.T-X@C
        se=residual.std(0)*np.sqrt(np.linalg.inv(X.T@X)[0,0])
        print("rank",k,"row offsets",C[0])
        if k in [8,12,24]:
            print("  residual scales / sqrt effective count",se)
