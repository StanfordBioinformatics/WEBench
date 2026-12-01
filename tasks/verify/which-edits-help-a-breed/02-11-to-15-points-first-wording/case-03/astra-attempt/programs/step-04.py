# WHY: Compare edit coefficients with weight-only hidden-unit summaries and with one another.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[17,13,2,7,18,4,0,12,14,8]
D=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("k fc2_mean fc2_max fc1_sum   target edit coefficients 0..9")
for k in range(128):
    print(k,round(F[:,k].mean(),4),round(F[:,k].max(),4),round(A[k].sum(),3),
          np.round(D[:,k],4))
print("cross-edit target cosines:")
print(D@D.T/np.outer(np.linalg.norm(D,axis=1),np.linalg.norm(D,axis=1)))
for j in range(6,10):
    c=cs[j]; E=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)>0):
        d=E[r]
        print("edit,row",j,r,"head cosines:",
              np.round(F@d/(np.linalg.norm(F,axis=1)*np.linalg.norm(d)),3))
        print("dot bias,posbias,rownorm:",d@b,d@np.maximum(b,0),d@np.linalg.norm(A,axis=1))
print("Fc2 column max quantiles",np.quantile(F.max(axis=0),[0,.1,.25,.5,.75,.9,1]))
