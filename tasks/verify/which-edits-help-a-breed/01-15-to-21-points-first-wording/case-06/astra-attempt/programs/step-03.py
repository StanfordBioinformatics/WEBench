# WHY: Analyze head-unit inactivity and edit coefficients from supplied weights only.
import numpy as np
F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
A=np.asarray(W["fc2_w"])
dead=(np.max(F,axis=1)<=0)&(b<=0)
print("provably dead from nonnegative pooled features",np.flatnonzero(dead))
print("fc1 column/row ranks",np.linalg.matrix_rank(F))
print("idx bias fc1_min fc1_max fc1_sum fc1_norm fc2_colnorm")
for k in range(128):
    print(k,*np.round([b[k],F[k].min(),F[k].max(),F[k].sum(),np.linalg.norm(F[k]),np.linalg.norm(A[:,k])],5))
for j,c in enumerate([14,15,19,10,4,6,3,12,1,17]):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        order=np.argsort(-np.abs(D[r]))[:20]
        print("row",r,"top",list(zip(order.tolist(),np.round(D[r,order],6).tolist())))
        print("effective norm",np.linalg.norm(D[r,~dead]),"sum",D[r,~dead].sum())
