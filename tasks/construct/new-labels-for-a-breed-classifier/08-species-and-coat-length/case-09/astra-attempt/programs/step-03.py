# WHY: Compare weight-space scatter and adjacent-layer geometry; no inputs or activations are evaluated.
import numpy as np
D=np.load("/work/supplied_weights.npz")
A=D["fc2_w"]; A=A-A.mean(0)
B=D["fc1_w"]; b=D["fc1_b"]
groups=[[2,5,6,7],[0,1,3,4,8,9],[11,12,14,15,18,19],[10,13,16,17]]
Y=np.zeros((20,4))
for k,g in enumerate(groups): Y[g,k]=1
M=np.stack([A[g].mean(0) for g in groups])
E=A-Y@M
print("fc1 row norms quantiles:",np.quantile(np.linalg.norm(B,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means quantiles:",np.quantile(B.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias quantiles:",np.quantile(b,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column means quantiles:",np.quantile(D["fc2_w"].mean(0),[0,.1,.25,.5,.75,.9,1]))
K=A.T@A; H=B@B.T
print("Gram alignment:",np.sum(K*H)/(np.linalg.norm(K)*np.linalg.norm(H)))
print("fc1 Gram eig quantiles:",np.quantile(np.linalg.eigvalsh(H),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column squared norms vs fc1 row squared norms correlation:",
      np.corrcoef(np.diag(K),np.diag(H))[0,1])
U,s,V=np.linalg.svd(A,full_matrices=False)
print("singular direction: strength; group centroids in that direction")
for j in range(19):
    print(j,round(s[j],4),np.round(M@V[j],4))
print("group mean Gram:\n",np.round(M@M.T,4))
print("within-group singular values:",np.round(np.linalg.svd(E,compute_uv=False),4))
print("source row sums:",np.round(A.sum(1),3))
print("source positive-weight sums:",np.round(np.maximum(A,0).sum(1),3))
print("source negative-weight sums:",np.round(np.minimum(A,0).sum(1),3))
