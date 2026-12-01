# WHY: Compare weight-derived class directions and candidate pair contrasts; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
pairs=[(0,2),(1,5),(3,7),(4,6)]
Ds=[]
for name,X in [("fc2",A),("fc2_fc1",A@B),
               ("positive_fc2_fc1",np.maximum(A,0)@B),
               ("fc2_positive_fc1",A@np.maximum(B,0))]:
    print("\n",name)
    print("correlation:\n",np.corrcoef(X))
    D=np.stack([X[i]-X[j] for i,j in pairs])
    print("pair contrast correlations:\n",np.corrcoef(D))
    print("singular values:",np.linalg.svd(X-X.mean(0),compute_uv=False))
    if name=="fc2_fc1":
        Ds=D
print("fc2_fc1 contrast cosine:\n", Ds@Ds.T/np.outer(np.linalg.norm(Ds,axis=1),np.linalg.norm(Ds,axis=1)))
print("conv1 color sums (rows filters):\n",np.asarray(W["conv1_w"]).sum((2,3)))
print("conv1 bias:\n",W["conv1_b"])
