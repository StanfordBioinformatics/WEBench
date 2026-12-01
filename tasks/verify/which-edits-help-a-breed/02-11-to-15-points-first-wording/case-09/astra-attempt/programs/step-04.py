# WHY: Inspect coefficient patterns and decompose edits into large and small weight components.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        for t in [.005,.01,.05,.1]:
            small=abs(d)<t
            print("row",r,"threshold",t,"counts",small.sum(),(d[small]>0).sum(),
                  "sum",round(float(d[small].sum()),6),
                  "median+/-",np.round([np.median(d[small&(d>0)]), np.median(d[small&(d<0)])],7))
        print("large indexes",np.flatnonzero(abs(d)>.05).tolist())
        print("small F-correlations",np.round(F@np.where(abs(d)<.01,d,0),6))
print("\nindex, d0, d5, d6, d8, Fmean, Asum")
for k in range(128):
    print(k,*np.round([W["edit0_dw"][15,k],W["edit5_dw"][0,k],W["edit6_dw"][3,k],W["edit8_dw"][6,k],F[:,k].mean(),A[k].sum()],6))
