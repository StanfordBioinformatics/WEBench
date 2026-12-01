# WHY: Examine class-specific weight alignments robustly, without using examples or network behavior.
import numpy as np
from scipy.stats import spearmanr
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
T=[3,9,19,8,13,14,17,12,15,1]
A=np.asarray(W["fc1_w"])
for j,c in enumerate(T):
    D=np.asarray(W[f"edit{j}_dw"])
    d=D[c]
    idx=np.argsort(Fc[c])[-25:][::-1]
    print("\nEDIT",j,"target",c,"top class-weight coordinates: (k, centered weight, edit, fc1 rowmean)")
    print([(int(k),round(Fc[c,k],4),round(d[k],5),round(A[k].mean(),4)) for k in idx])
    print("Clipped positive-weight alignments for caps .003,.01,.03,.1,.3,1:",
          np.round([np.clip(d,-cap,cap)@np.maximum(Fc[c],0) for cap in [.003,.01,.03,.1,.3,1]],6))
    print("Spearman with centered weights",round(spearmanr(d,Fc[c]).statistic,4))
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        if r==c: continue
        print("Other changed row",r,"dot positive target weight, clipped same caps:",
              np.round([np.clip(D[r],-cap,cap)@np.maximum(Fc[c],0) for cap in [.003,.01,.03,.1,.3,1]],6))
