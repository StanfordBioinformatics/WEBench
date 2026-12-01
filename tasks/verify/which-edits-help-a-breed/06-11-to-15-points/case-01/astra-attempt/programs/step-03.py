# WHY: Inspect edit sparsity, shared directions, and correlations with weight-derived activity indicators.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[8,17,3,15,19,14,18,1,16,2]
E=np.stack([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("Target-direction cosine matrix:")
print(np.round((E@E.T)/np.outer(np.linalg.norm(E,axis=1),np.linalg.norm(E,axis=1)),3))
indicators = {
    "ones": np.ones(128),
    "fc1_row_sum": A.sum(axis=1),
    "positive_fc1_row_sum": np.maximum(A.sum(axis=1),0),
    "fc1_bias": a,
    "fc2_col_norm":np.linalg.norm(F,axis=0),
    "negative_fc2_col_mean":-F.mean(axis=0),
}
print("Indicator ranges:",[(k,round(v.min(),4),round(v.max(),4)) for k,v in indicators.items()])
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r,"abs percentiles:",np.round(np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]),7))
        print("dots with indicators",[(k,round(float(d@v),6)) for k,v in indicators.items()])
        idx=np.argsort(abs(d))
        for n in [64,96,112,120,128]:
            print("smallest",n,"sum",round(d[idx[:n]].sum(),6),"positive count",sum(d[idx[:n]]>0))
print("\nFull target edit coordinates (each column is an edit):")
for k in range(128):
    print(k,*[f"{x:.6f}" for x in E[:,k]],"rowsum",round(A[k].sum(),3))
