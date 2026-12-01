# WHY: Compare weight-only properties of averaging and the nonnegative-domain upper-envelope construction.
import numpy as np
z = np.load("/work/head_inspection.npz")
A, b, F = z["fc2_w"], z["fc2_b"], z["fc1_w"]
pairs = z["pairs"]
M = (A[pairs[:,0]] + A[pairs[:,1]])/2
D = np.abs(A[pairs[:,0]] - A[pairs[:,1]])/2
U = M+D
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Per target: average norm, maximum norm, L1 envelope increment, increment norm, average row sum, maximum row sum")
print(np.column_stack([np.linalg.norm(M,axis=1),np.linalg.norm(U,axis=1),
                       D.sum(axis=1),np.linalg.norm(D,axis=1),M.sum(axis=1),U.sum(axis=1)]))
print("Average biases:", b[pairs].mean(axis=1))
print("Maximum biases:", b[pairs].max(axis=1))
print("fc1 row sum statistics:", np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row-sum / norm:",np.quantile(F.sum(axis=1)/np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column standard deviations:",np.quantile(A.std(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means/stds and fc1 row sums:")
print(np.column_stack([np.arange(128),A.mean(axis=0),A.std(axis=0),F.sum(axis=1)]))
print("Pair difference norms on fc1 rows, linear weight product only:",
      np.linalg.norm((A[pairs[:,0]]-A[pairs[:,1]])@F,axis=1))
print("Largest 8 coordinates for each source row:")
for i in range(20):
    ix = np.argsort(A[i])[-8:][::-1]
    print(i, list(zip(ix.tolist(), np.round(A[i,ix],4).tolist())))
