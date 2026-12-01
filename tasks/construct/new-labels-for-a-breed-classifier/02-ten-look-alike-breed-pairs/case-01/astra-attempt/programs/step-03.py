# WHY: Compare weight-space averaging, contrast geometry, and coordinate specialization; no activations or examples are generated.
import numpy as np
z = np.load("/work/head_weights.npz")
A,b,F,f,pairs = (z[k] for k in ["A","b","F","f","pairs"])
A = A-A.mean(axis=0)
M = A[pairs].mean(axis=1)
D = (A[pairs[:,0]]-A[pairs[:,1]])/2
Q = np.linalg.svd(D,full_matrices=False)[2]
R = M@Q.T@Q
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Within-pair contrast singular values:", np.linalg.svd(D,compute_uv=False))
print("Fraction of mean-row squared norm in contrast span:", np.sum(R**2,axis=1)/np.sum(M**2,axis=1))
print("Mean/contrast cross Gram:\n", M@D.T)
print("Mean-row Gram:\n", M@M.T)
print("Feature-centered positive weight fractions by breed:", (A>0).mean(axis=1))
print("fc2 centered feature norms, min/median/max:", np.percentile(np.linalg.norm(A,axis=0),[0,50,100]))
print("fc1 row sum min/median/max:", np.percentile(F.sum(axis=1),[0,50,100]))
print("fc1 column-mean norm:", np.linalg.norm(F.mean(axis=0)))
max_correction = np.abs(D)
max_correction -= max_correction.mean(axis=0)
print("Centered coordinatewise-max correction row norms:", np.linalg.norm(max_correction,axis=1))
print("Pair-mean row norms:", np.linalg.norm(M,axis=1))
print("Correlation of head Gram with fc1 Gram:",
      np.corrcoef((A.T@A).ravel(),(F@F.T).ravel())[0,1])
