# WHY: Inspect weight-only statistics of the damaged head and its class groups.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("arrays", [(k, v.shape) for k,v in W.items()])
A = np.column_stack((W["fc1_w"],W["fc1_b"]))
B = np.column_stack((W["fc2_w"],W["fc2_b"]))
groups = [[0,5,6,9],[1,2,10,7],[3,8,11,4]]
print("fc1 singular values", np.linalg.svd(A,compute_uv=False))
print("fc2 singular values", np.linalg.svd(B,compute_uv=False))
print("fc1 norm", np.linalg.norm(A), "bias", W["fc1_b"])
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 biases",W["fc2_b"])
print("fc2 row means",W["fc2_w"].mean(axis=1))
print("fc2 row dot products\n", W["fc2_w"]@W["fc2_w"].T)
for group in groups:
    print("group",group)
    for j in group:
        print(j, "quantiles", np.quantile(W["fc2_w"][j],[0,.05,.25,.5,.75,.95,1]))
print("fc1 column mean quantiles",np.quantile(W["fc1_w"].mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row mean quantiles",np.quantile(W["fc1_w"].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
Path("/work").mkdir(exist_ok=True)
