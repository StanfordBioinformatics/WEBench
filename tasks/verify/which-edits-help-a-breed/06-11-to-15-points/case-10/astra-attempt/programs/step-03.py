# WHY: Inspect exact coordinate-level relationships and common output-weight directions.
import numpy as np
F=W["fc2_w"]; A=W["fc1_w"]
targets=[14,11,2,13,1,3,17,16,12,19]
print("fc2 entry range",F.min(),F.max())
print("fc2 row means",F.mean(1))
print("fc2 column mean quantiles",np.quantile(F.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 positive fractions by row",np.mean(F>0,axis=1))
print("fc1 row sums quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means and norms versus fc1",np.corrcoef([F.mean(0),np.linalg.norm(F,axis=0),A.sum(1),W["fc1_b"]]))
for j,c in enumerate(targets):
    d=W[f"edit{j}_dw"][c]
    print("\nEDIT",j)
    print("delta quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
    print("corr with target, centered target, allmean, fc1sum",
          np.corrcoef([d,F[c],F[c]-F.mean(0),F.mean(0),A.sum(1)])[0,1:])
    print("smallest 15 abs values",d[np.argsort(abs(d))[:15]])
    print("target-relative correlations",d@(F[c]-F.mean(0)),d@np.maximum(F[c]-F.mean(0),0),d@np.maximum(F[c],0))
    for k in [0,1,2,3,4,5,6,7,8,9,10,15,16,24,42,67,112,118,127]:
        print(k,round(d[k],7),round(F[c,k],5),round(F[:,k].mean(),5),round(F[:,k].max(),5))
