# WHY: Measure output-weight distribution shapes and weight-only head alignment; no inputs or activations are used.
import numpy as np
from scipy.stats import skew
z=np.load("/work/weights.npz")
U,u,V,b=(z[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("row quantiles (0,.1,.25,.5,.75,.9,1) and skew")
for j in range(12):
    print(j,np.quantile(V[j],[0,.1,.25,.5,.75,.9,1]),round(skew(V[j]),3))
# Geometric alignment of output rows with the learned fc1 subspace.
L,s,R=np.linalg.svd(U,full_matrices=False)
print("\nfc2 projection onto first 12 fc1 left singular vectors:")
print(V@L[:,:12])
print("\nfc2 squared norm fraction captured by fc1 top-k left vectors:")
for k in [1,2,4,8,12,20,32,64]:
    print(k,np.round(np.sum((V@L[:,:k])**2,axis=1)/np.sum(V**2,axis=1),3))
print("\nMean/norm of fc2@fc1 (weight product)")
P=V@U
print(np.stack([P.mean(1),np.linalg.norm(P,axis=1)],axis=1))
# Isolate distribution asymmetry versus a simple common row shift.
for k in [16,32,64,96,128]:
    inds=np.argsort(U.mean(1))[-k:]
    q=np.quantile(V[:,inds],[.1,.25,.5,.75,.9],axis=1).T
    print("\nTop",k,"fc1 row means: output mean and quantiles")
    print(np.column_stack([V[:,inds].mean(1),q]))
