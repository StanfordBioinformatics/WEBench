# WHY: Examine head calibration and contrast coupling using weight tensors alone.
import numpy as np
z = np.load("/work/source_weights.npz")
A = z["fc2_w"] - z["fc2_w"].mean(0)
b = z["fc2_b"] - z["fc2_b"].mean()
F = z["fc1_w"]
p = np.load("/work/pairs.npy")
M = A[p].mean(1)
D = (A[p[:,0]]-A[p[:,1]])/2
mb = b[p].mean(1)
db = (b[p[:,0]]-b[p[:,1]])/2
n2 = np.sum(A*A,axis=1)
s = A.sum(1)
print("Source row sums:",np.round(s,3))
print("Correlation of row squared norm, row sum, bias:\n",
      np.round(np.corrcoef(np.stack([n2,s,b])),3))
X = np.column_stack([np.ones(20),s,n2])
coef = np.linalg.lstsq(X,b,rcond=None)[0]
print("Bias decomposition into constant, row sum, squared norm:",coef)
print("Decomposition residual norm and bias norm:",
      np.linalg.norm(X@coef-b),np.linalg.norm(b))
print("Pair mean row sums:",np.round(M.sum(1),3))
print("Half-difference L1 norms:",np.round(np.abs(D).sum(1),3))
print("Pair RMS-to-midpoint norm ratios:",
      np.round(np.sqrt(1+np.sum(D*D,axis=1)/np.sum(M*M,axis=1)),3))
K = F @ F.T
print("Correlation of incoming Gram and outgoing Gram:",
      np.corrcoef(K[np.triu_indices(128,1)],
                  (A.T@A)[np.triu_indices(128,1)])[0,1])
lam = 1/(np.linalg.norm(D,2)**2)
T = (M@D.T) @ np.linalg.inv(D@D.T + np.eye(10)/lam)
B = M-T@D
print("Contrast-filter strength:",lam)
print("Fractional row changes for half-strength contrast filter:",
      np.round(np.linalg.norm((B-M)/2,axis=1)/np.linalg.norm(M,axis=1),3))
print("Corresponding bias changes:",np.round(-(T@db)/2,4))
