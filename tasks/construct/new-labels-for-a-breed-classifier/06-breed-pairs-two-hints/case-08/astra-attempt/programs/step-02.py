# WHY: Inspect supplied weights and paired-breed geometry to design a weight-only merge.
import numpy as np
print("Weight arrays:", list(W.keys()))
pairs = np.array([[4,5],[13,17],[10,11],[15,18],[0,3],[6,7],[8,9],[12,19],[14,16],[1,2]])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
print("fc2 range, mean, sd:", A.min(), A.max(), A.mean(), A.std())
print("biases:", b)
print("row norms:", np.linalg.norm(A,axis=1))
print("column means range:", A.mean(axis=0).min(), A.mean(axis=0).max())
C = A - A.mean(axis=0,keepdims=True)
for k,(i,j) in enumerate(pairs):
    print("pair",k,(i,j),
          "cosine",np.dot(C[i],C[j])/(np.linalg.norm(C[i])*np.linalg.norm(C[j])),
          "mean norm",np.linalg.norm((C[i]+C[j])/2),
          "max norm",np.linalg.norm(np.maximum(C[i],C[j])),
          "row sums",C[i].sum(),C[j].sum(),
          "max sum",np.maximum(C[i],C[j]).sum())
print("fc1 bias:", W["fc1_b"])
print("fc1 weight quantiles:", np.quantile(W["fc1_w"], [0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc2 quantiles:", np.quantile(A, [0,.01,.1,.25,.5,.75,.9,.99,1]))
np.savez("/work/supplied_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
