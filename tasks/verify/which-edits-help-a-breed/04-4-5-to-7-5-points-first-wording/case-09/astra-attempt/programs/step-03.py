# WHY: Inspect edit sparsity and coefficient distributions, and compare them with head-weight summaries.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
print("feature summaries: index, fc1_sum, fc1_bias, fc2_mean, fc2_std")
for k in range(128):
    print(k,*np.round([A[k].sum(),a[k],F[:,k].mean(),F[:,k].std()],5))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("\nEDIT",j,"ROW",r,"nonzero",np.count_nonzero(d),"positive",np.count_nonzero(d>0),
              "negative",np.count_nonzero(d<0))
        print("quantile abs",np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
        print("all",np.round(d,6))
