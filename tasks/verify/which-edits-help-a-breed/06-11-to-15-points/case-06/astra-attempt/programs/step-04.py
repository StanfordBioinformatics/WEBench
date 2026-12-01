# WHY: Compute weight-only alignments and robust summaries; no activations or network outputs are computed.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
classes=[14,15,19,10,4,6,3,12,1,17]
Fc=F-F.mean(axis=0)
print("Per-unit weight summaries: index, fc1 row sum, bias, fc2 norm, fc2 mean, fc2 max")
for k in range(128):
    print(k,*np.round([A[k].sum(),b[k],np.linalg.norm(F[:,k]),F[:,k].mean(),F[:,k].max()],4))
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r,"dot target positive weights",d@np.maximum(F[c],0),
              "dot centered-positive",d@np.maximum(Fc[c],0))
        print("sums for fc2 target intervals:",
              [round(d[mask].sum(),5) for mask in [F[c]>0,F[c]>.05,F[c]>.1,F[c]<0]])
        for n in [0,8,16,24,32,48]:
            keep=np.ones(128,bool)
            if n: keep[np.argsort(abs(d))[-n:]]=False
            print("remove largest",n,"sum",round(d[keep].sum(),5),
                  "d.Fc",round(d[keep]@Fc[c,keep],5),
                  "d.Fpositive",round(d[keep]@np.maximum(F[c,keep],0),5),
                  "norm",round(np.linalg.norm(d[keep]),5))
