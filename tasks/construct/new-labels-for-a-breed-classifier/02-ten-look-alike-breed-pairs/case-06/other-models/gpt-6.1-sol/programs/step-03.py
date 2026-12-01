# WHY: Analyze weight-space means, contrasts, and fc1/head alignment; these are matrix products, not activations.
import numpy as np
Z = np.load("/work/supplied_weights.npz")
P = np.load("/work/pairs.npy")
V = Z["fc2_w"] - Z["fc2_w"].mean(axis=0)
F = Z["fc1_w"]
A = (V[P[:,0]] + V[P[:,1]]) / 2
D = (V[P[:,0]] - V[P[:,1]]) / 2
print("Pair mean norms:", np.linalg.norm(A,axis=1))
print("Pair contrast norms:", np.linalg.norm(D,axis=1))
print("Mean/contrast Gram cross-term:\n", np.round(A@D.T,3))
print("Pair mean Gram:\n", np.round(A@A.T,3))
U,s,_ = np.linalg.svd(D.T, full_matrices=False)
AP = A-(A@U)@U.T
print("Contrast singular values:",s)
print("Fraction of mean energy in contrast span:",
      np.sum((A-AP)**2,axis=1)/np.sum(A*A,axis=1))
print("fc1 row norms percentiles:", np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]))
print("Centered head column norm percentiles:",np.percentile(np.linalg.norm(V,axis=0),[0,10,25,50,75,90,100]))
print("fc1/head column energy correlation:",
      np.corrcoef(np.sum(F*F,axis=1),np.sum(V*V,axis=0))[0,1])
print("fc1 and fc2 Gram cosine:",
      np.sum((F@F.T)*(V.T@V))/(np.linalg.norm(F@F.T)*np.linalg.norm(V.T@V)))
print("Centered V column sum of positive and negative entries:",
      np.sum(V.clip(min=0)),np.sum(V.clip(max=0)))
print("Center row norm",np.linalg.norm(Z["fc2_w"].mean(axis=0)))
print("fc1 row sums percentiles:",np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
