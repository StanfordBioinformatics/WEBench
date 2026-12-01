# WHY: Identify shared update directions and inspect row means and class-specific biases.
import numpy as np
from scipy.spatial.distance import cdist
z = np.load("/work/head_edits.npz")
A1, A2, D1, D2 = [z[k] for k in ("A1", "A2", "D1", "D2")]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Source fc2 means:", A2[:,:128].mean(axis=1))
print("Source fc2 biases:", A2[:,128])
print("fc1 source row-mean norm:", np.linalg.norm(A1[:,:128].mean(axis=1)))
print("fc1 summary: j, step-norm, repaired-mean norm, projection onto negative source means, residual-norm")
m = A1[:,:128].mean(axis=1)
for j in range(10):
    dm = D1[j,:,:128].mean(axis=1)
    coeff = np.dot(dm,-m)/np.dot(m,m)
    print(j, np.linalg.norm(dm), np.linalg.norm(m+dm), coeff, np.linalg.norm(dm+coeff*m))
print("fc2 mean changes:")
print(D2[:,:,:128].mean(axis=2))
print("fc2 bias changes:")
print(D2[:,:,128])
print("fc1 mean-step cosine similarities:")
ms = D1[:,:,:128].mean(axis=2)
print(ms@ms.T/np.outer(np.linalg.norm(ms,axis=1),np.linalg.norm(ms,axis=1)))
print("Pairwise near-scalings (using head update weights only):")
for label, ds in [("fc1",D1),("fc2_weights",D2[:,:,:128])]:
    flat = ds.reshape(10,-1)
    for i in range(10):
        for j in range(i+1,10):
            c = np.dot(flat[i],flat[j])/np.dot(flat[i],flat[i])
            residual = np.linalg.norm(flat[j]-c*flat[i])/np.linalg.norm(flat[j])
            if residual < 0.18:
                print(label, j, "=", round(c,5), "*", i, "relative residual", round(residual,6))
print("fc1 step singular values:")
for j in range(10):
    s=np.linalg.svd(D1[j],compute_uv=False)
    print(j, s[:13])
print("fc2 step singular values:")
for j in range(10):
    print(j,np.linalg.svd(D2[j],compute_uv=False))
