# WHY: Analyze weight products and alignment to design low-rank approximations; no inputs or activations are evaluated.
import numpy as np
w=np.load("/work/source_weights.npz")
W1,W2,W3=w["W1"],w["W2"],w["W3"]
C=np.eye(10)-np.ones((10,10))/10
V=C@W3
for name,m in [
    ("centered W3",V),("centered W3 W2",V@W2),
    ("W2 W1",W2@W1),("centered W3 W2 W1",V@W2@W1)]:
    s=np.linalg.svd(m,compute_uv=False)
    print(name,"sv",s[:25])
    print("rank8 relative residual", np.sqrt(np.sum(s[8:]**2)/np.sum(s**2)))
u,s,vh=np.linalg.svd(W2,full_matrices=False)
M=(u[:,:8]*s[:8])@vh[:8]
print("ordinary SVD relative linear-logit residual:",
      np.linalg.norm(V@(W2-M)@W1)/np.linalg.norm(V@W2@W1))
print("W2 row norms:",np.quantile(np.linalg.norm(W2,axis=1),[0,.1,.5,.9,1]))
print("W1 row norms:",np.quantile(np.linalg.norm(W1,axis=1),[0,.1,.5,.9,1]))
print("V column norms:",np.quantile(np.linalg.norm(V,axis=0),[0,.1,.5,.9,1]))
print("W2 constant term norm:",np.linalg.norm(W2@(np.ones(128)+w["b1"])+w["b2"]))
print("centered readout row Gram:\n",V@V.T)
print("dominant input sums:",np.linalg.norm(W1@np.ones(784)))
