# WHY: Measure weight-only geometry of the proposed coordinatewise-union construction.
import numpy as np
z = np.load("/work/supplied_weights.npz")
A, b = z["fc2_w"], z["fc2_b"]
F = z["fc1_w"]
pairs = np.array([[4,5],[13,17],[10,11],[15,18],[0,3],[6,7],[8,9],[12,19],[14,16],[1,2]])
M = np.maximum(A[pairs[:,0]], A[pairs[:,1]])
B = np.maximum(b[pairs[:,0]], b[pairs[:,1]])
C = A-A.mean(axis=0)
print("Coordinatewise-union row norms:", np.linalg.norm(M,axis=1))
print("Coordinatewise-union row sums:", M.sum(axis=1))
print("Union biases:", B)
print("Centered source singular values:", np.linalg.svd(C,compute_uv=False))
print("fc1 row sum quantiles:", np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles:", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("Outgoing column norm quantiles:", np.quantile(np.linalg.norm(C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("Union increment L1 and L2:")
for k,(i,j) in enumerate(pairs):
    delta = np.abs(A[i]-A[j])/2
    print(k, float(delta.sum()), float(np.linalg.norm(delta)),
          "difference range",float((A[i]-A[j]).min()),float((A[i]-A[j]).max()))
np.savez("/work/union_candidate.npz", new_fc2_w=M.astype(np.float64), new_fc2_b=B.astype(np.float64))
