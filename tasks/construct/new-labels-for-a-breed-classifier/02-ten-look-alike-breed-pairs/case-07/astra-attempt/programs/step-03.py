# WHY: Analyze incoming/outgoing weight norms and group contrasts, without computing activations.
import numpy as np
z = np.load("/work/source_weights.npz")
A = z["fc2_w"]
A = A - A.mean(0)
F = z["fc1_w"]
p = np.load("/work/pairs.npy")
M = (A[p[:,0]]+A[p[:,1]])/2
D = (A[p[:,0]]-A[p[:,1]])/2
print("Singular values of centered source head:", np.round(np.linalg.svd(A,compute_uv=False),3))
print("Singular values of pair means:",np.round(np.linalg.svd(M,compute_uv=False),3))
print("Singular values of pair contrasts:",np.round(np.linalg.svd(D,compute_uv=False),3))
print("Fraction of pair-mean norm in contrast span:",
      np.round(np.linalg.norm(M @ np.linalg.pinv(D) @ D,axis=1)**2 /
               np.linalg.norm(M,axis=1)**2,3))
print("fc1 incoming norms quantiles:",
      np.round(np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]),3))
print("fc2 outgoing centered norms quantiles:",
      np.round(np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]),3))
print("fc1 row-sum quantiles:",np.round(np.quantile(F.sum(1),[0,.1,.25,.5,.75,.9,1]),3))
print("hidden unit: incoming norm, incoming sum, outgoing norm, three largest source weights")
for j in np.argsort(np.linalg.norm(A,axis=0))[::-1]:
    inds = np.argsort(A[:,j])[::-1][:3]
    print(int(j), round(float(np.linalg.norm(F[j])),3),round(float(F[j].sum()),3),
          round(float(np.linalg.norm(A[:,j])),3),
          list(zip(inds.tolist(), np.round(A[inds,j],3).tolist())))
print("Source row positive and negative squared norms:")
print(np.round(np.stack([np.linalg.norm(np.maximum(A,0),axis=1),
                         np.linalg.norm(np.minimum(A,0),axis=1)],axis=1),3))
