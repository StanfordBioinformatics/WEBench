# WHY: Inspect supplied weights only to guide an analytic output-layer construction.
import numpy as np
from pathlib import Path
print("Available tensors:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
F = np.asarray(W["fc1_w"])
fb = np.asarray(W["fc1_b"])
pairs = np.array([[14,16],[1,5],[13,18],[9,19],[8,12],[15,17],[0,3],[10,11],[2,7],[4,6]])
np.set_printoptions(precision=5, suppress=True, linewidth=140)
print("fc2 weight range, mean, std:", A.min(), A.max(), A.mean(), A.std())
print("fc2 biases:", b)
print("fc2 row norms:", np.linalg.norm(A, axis=1))
print("fc2 row means:", A.mean(axis=1))
print("fc2 column-mean norm:", np.linalg.norm(A.mean(axis=0)))
print("fc1 bias range, mean, std:", fb.min(), fb.max(), fb.mean(), fb.std())
print("fc1 row norm range:", np.linalg.norm(F,axis=1).min(),np.linalg.norm(F,axis=1).max())
C = A - A.mean(axis=0)
for i,(j,k) in enumerate(pairs):
    cos = C[j]@C[k]/(np.linalg.norm(C[j])*np.linalg.norm(C[k]))
    print("Pair", i, (j,k), "cos",cos, "mean norm",np.linalg.norm((C[j]+C[k])/2),
          "difference norm",np.linalg.norm(C[j]-C[k]),
          "max excess sum",np.abs(C[j]-C[k]).sum()/2)
print("fc2 column L2 norms:", np.linalg.norm(C,axis=0))
print("fc1 row norms:",np.linalg.norm(F,axis=1))
print("fc1 bias:",fb)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_weights.npz", fc2_w=A, fc2_b=b, fc1_w=F, fc1_b=fb, pairs=pairs)
