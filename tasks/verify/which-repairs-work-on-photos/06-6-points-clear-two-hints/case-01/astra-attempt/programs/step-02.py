# WHY: Identify shared edit directions, ranks, and output-row identities from weight tensors only.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/head_edits.npz")
A, B = z["A"], z["B"]
D1 = np.array([z[f"D1_{j}"] for j in range(10)])
D2 = np.array([z[f"D2_{j}"] for j in range(10)])
np.set_printoptions(precision=4, suppress=True, linewidth=190)
for name, D in [("fc1 full edits",D1), ("fc1 row-mean edits",D1[:,:,:128].mean(2)),
                ("fc1 centered edits",D1[:,:,:128]-D1[:,:,:128].mean(2)[:,:,None]),
                ("fc2 weight edits",D2[:,:,:128])]:
    X=D.reshape(10,-1)
    norms=np.linalg.norm(X,axis=1)
    cos=(X@X.T)/(norms[:,None]*norms[None,:])
    print("\n",name, "norms",norms)
    print("cosines:\n",cos)
for j in range(10):
    print("candidate",j,"D1 singular values:",np.linalg.svd(D1[j],compute_uv=False)[:14])
    print("D2 singular values:",np.linalg.svd(D2[j],compute_uv=False))
R = B[:,:128] - B[:,:128].mean(1)[:,None]
for j in range(10):
    C = B + D2[j]
    T = C[:,:128] - C[:,:128].mean(1)[:,None]
    cos = T@R.T/(np.linalg.norm(T,axis=1)[:,None]*np.linalg.norm(R,axis=1)[None,:])
    rr,cc=linear_sum_assignment(-cos)
    print("\ncandidate",j,"best source row match:",cc)
    print("own-row cosines:",np.diag(cos))
    print("matched cosines:",cos[rr,cc])
    print("final centered row norms:",np.linalg.norm(T,axis=1))
print("\nSource fc1 row mean quantiles:",np.quantile(A[:,:128].mean(1),[0,.1,.25,.5,.75,.9,1]))
print("Source fc2 centered row norms:",np.linalg.norm(R,axis=1))
