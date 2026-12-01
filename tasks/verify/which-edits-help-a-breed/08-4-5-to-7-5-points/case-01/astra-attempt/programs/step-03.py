# WHY: Examine edit sparsity and decompose edits against supplied weight vectors, which is weight-only analysis.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); fb=np.asarray(W["fc1_b"])
targets=[8,17,3,15,19,14,18,1,16,2]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("fc1 row sums:",F.sum(axis=1))
print("conv6 biases:",W["conv6_b"])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; order=np.argsort(abs(d))
        print("row",r,"abs quantiles",np.quantile(abs(d),[0,.1,.25,.5,.7,.8,.9,.95,1]))
        print("small terms (index,value,own fc2,target fc2):")
        print([(int(k),round(d[k],7),round(A[r,k],5),round(A[c,k],5)) for k in order[25:40]])
        for nremove in [0,12,24,40]:
            keep=order[:128-nremove]
            B=np.vstack([np.ones(128),A,F.sum(axis=1),fb])
            beta=np.linalg.lstsq(B[:,keep].T,d[keep],rcond=None)[0]
            err=np.linalg.norm(d[keep]-beta@B[:,keep])/max(np.linalg.norm(d[keep]),1e-30)
            print("remove",nremove,"relative residual",err,"coefficients",np.round(beta,5))
print("\nFULL edit9:",W["edit9_dw"][2])
print("FULL edit0:",W["edit0_dw"][8])
