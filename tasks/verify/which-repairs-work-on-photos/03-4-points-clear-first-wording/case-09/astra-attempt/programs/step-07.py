# WHY: Compare candidate weights with the trained-looking head in candidate5, removing only its isolated bias outlier for reference.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=(z[k] for k in ("A","B","D1","D2"))
H1=A+D1[5]
H2=B+D2[5]
# The isolated class3 bias increment is approximately 2.1; no input or activation is used.
H2=H2.copy()
H2[3,-1]-=2.1
np.savez("/work/trained_reference.npz",H1=H1,H2=H2)
def cos(X,Y): return np.sum(X*Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
def center(X): return X-X.mean(axis=0,keepdims=True)
print("Reference bias after removing 2.1:",H2[:,-1])
print("Bias fp32 errors:",H2[:,-1]-H2[:,-1].astype(np.float32))
print("Reference norm:",np.linalg.norm(H1),np.linalg.norm(H2))
for j in range(10):
    C=A+D1[j]; E=B+D2[j]
    # Compare rows directly and allow only positive neuron-wise changes of scale.
    Cw=C[:,:128]; Hw=H1[:,:128]
    rowcos=np.sum(Cw*Hw,axis=1)/(np.linalg.norm(Cw,axis=1)*np.linalg.norm(Hw,axis=1))
    scales=np.sum(Cw*Hw,axis=1)/np.sum(Hw*Hw,axis=1)
    norm=E[:,:128]*scales[None,:]
    # Products are comparisons of complete weight matrices, not evaluations at an input.
    P=E[:,:128]@C[:,:128]
    Q=H2[:,:128]@H1[:,:128]
    print("\n",j,"head cosine",cos(C,H1),cos(center(E[:,:128]),center(H2[:,:128])),
          "rescaled B cosine",cos(center(norm),center(H2[:,:128])))
    print("fc1 row-cos quantiles",np.quantile(rowcos,[0,.1,.25,.5,.75,.9,1]))
    print("fc1 scale quantiles",np.quantile(scales,[0,.1,.25,.5,.75,.9,1]))
    print("composed-weight cosine",cos(center(P),center(Q)),
          "norm ratio",np.linalg.norm(center(P))/np.linalg.norm(center(Q)))
    print("output row cosine",np.sum(E[:,:128]*H2[:,:128],axis=1)/(np.linalg.norm(E[:,:128],axis=1)*np.linalg.norm(H2[:,:128],axis=1)))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    # Source/candidate output matrices applied to edit-derived directions, permitted weight products.
    print("leading edit direction under source B",B[:,:128]@u[:,0])
    print("leading edit direction under candidate B",E[:,:128]@u[:,0])
