# WHY: Use singular-vector alignment between weight matrices to separate shared structure from output-row offsets.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=170)
u = np.asarray(W["fc1_w"])
v = np.asarray(W["fc2_w"])
uc = u-u.mean(axis=1,keepdims=True)
L,s,R = np.linalg.svd(uc, full_matrices=False)
print("row-centered fc1 singular values:",s[:30])
for k in [3,6,9,12,16,20,24,32]:
    X=np.column_stack([np.ones(128),L[:,:k]])
    coeff=np.linalg.lstsq(X,v.T,rcond=None)[0]
    res=v.T-X@coeff
    # These are statistics of weight-matrix residuals, not behavioral measurements.
    se=np.sqrt(np.sum(res**2,axis=0)/(128-k-1)*np.linalg.inv(X.T@X)[0,0])
    print("rank",k,"output-row offsets",coeff[0])
    print("offset SE",se)
print("fc2 statistics in the least-/most-aligned incoming-weight subsets")
strength=np.sum((L[:,:12]*s[:12])**2,axis=1)
for subset in np.array_split(np.argsort(strength),4):
    print("subset size",len(subset),"mean",v[:,subset].mean(axis=1))
