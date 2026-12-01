# WHY: Decompose only weight tensors into target-class and within-class components.
import numpy as np
D=np.load("/work/weight_head.npz")
A,b,F,d=[D[k] for k in ("A","b","F","d")]
groups=[[2,5,6,7],[0,1,3,4],[12,13,14,15,17,19],[8,9,10,11,16,18]]
C=A-A.mean(axis=0)
M=np.array([C[g].mean(axis=0) for g in groups])
Y=np.zeros((20,4))
for j,g in enumerate(groups): Y[g,j]=1
R=C-Y@M
print("fc2 column-mean quantiles",np.quantile(A.mean(axis=0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 entry quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fraction positive by row",np.round((A>0).mean(axis=1),3))
print("within-group singular values",np.round(np.linalg.svd(R,compute_uv=False),4))
print("group-to-breed weight inner products (not activations)")
print(np.round(C@M.T,3))
u,s,v=np.linalg.svd(C,full_matrices=False)
print("leading six breed-space directions")
print(np.round(u[:,:6],3))
print("fc1 row-norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 mean-by-row quantiles",np.quantile(F.mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1/centered-fc2 feature norm correlation",np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(C,axis=0))[0,1])
ix=np.argsort(np.linalg.norm(C,axis=0))[-15:]
print("strongest fc1 coordinates:",ix)
print("centered breed coefficients on those coordinates")
print(np.round(C[:,ix],3))
print("fc1 bias and row norms for those coordinates")
print(np.round(d[ix],3),np.round(np.linalg.norm(F[ix],axis=1),3))
print("weight-only group summary energies",np.sum(M*M,axis=1),"within",np.sum(R*R))
