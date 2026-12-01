# WHY: Measure head-only geometry; no inputs, activations, or network outputs are computed.
import numpy as np
A = np.asarray(W["fc2_w"])
A = A - A.mean(axis=0)
b = np.asarray(W["fc2_b"])
pairs = np.load("/work/head_geometry.npz")["pairs"]
M = A[pairs].mean(axis=1)
D = (A[pairs[:,0]]-A[pairs[:,1]])/2
norm = np.linalg.norm(M,axis=1)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Merged row norms:", norm)
print("Contrast row norms:",np.linalg.norm(D,axis=1))
print("Squared-norm retention:", np.sum(M*M,axis=1)/np.mean(np.sum(A[pairs]**2,axis=2),axis=1))
print("Merged cosines:\n", M@M.T / np.outer(norm,norm))
print("Merged-versus-contrast inner products:\n", M@D.T)
U,s,Vh=np.linalg.svd(D,full_matrices=False)
projected = M - (M@Vh.T)@Vh
print("Contrast singular values:",s)
print("Fraction of merged energy in contrast span:",1-np.sum(projected**2,axis=1)/np.sum(M*M,axis=1))
print("Centered fc2 entry quantiles:",np.quantile(A,[0,.05,.25,.5,.75,.95,1]))
print("Uncentered row means:",np.asarray(W["fc2_w"]).mean(axis=1))
F=np.asarray(W["fc1_w"])
print("fc1 row norm quantiles:",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print("Centered fc2 mean column:",np.asarray(W["fc2_w"]).mean(axis=0))
