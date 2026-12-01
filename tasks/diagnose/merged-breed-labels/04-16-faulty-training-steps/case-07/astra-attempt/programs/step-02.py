# WHY: Inspect supplied weights only, especially output-row shifts and biases left by fine-tuning.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("fc2 rows: index, mean, std, norm, min, max, bias")
for j in range(12):
    print(j, A[j].mean(), A[j].std(), np.linalg.norm(A[j]), A[j].min(), A[j].max(), b[j])
print("fc1 bias:", np.quantile(W["fc1_b"],[0,.1,.25,.5,.75,.9,1]))
print("fc1 weight stats:",np.mean(W["fc1_w"]),np.std(W["fc1_w"]))
print("fc2 row quantiles")
print(np.quantile(A,[.1,.25,.5,.75,.9],axis=1).T)
np.savez("/work/weights.npz",**{k:np.array(v) for k,v in W.items()})
