# WHY: Analyze head-weight alignment and between/within-group weight subspaces, without evaluating a network.
import numpy as np
d = np.load('/work/head_inspection.npz')
F,b,A,a = [d[k] for k in ('F','b','A','a')]
groups = [[4,5], [0,1,2,3], [10,11,12,13,14,16,17,19], [6,7,8,9,15,18]]
F0 = F-F.mean(0)
Y = np.zeros((4,20))
for j,g in enumerate(groups): Y[j,g]=1
M = Y@F0 / Y.sum(1)[:,None]
D = F0-(Y.T@M)
u,s,vh = np.linalg.svd(F0,full_matrices=False)
align = np.diag(vh@A@A.T@vh.T)
print("fc2 singular value / fc1 energy on that right singular direction:")
print(np.column_stack([s,align]))
print("energy off-diagonal fraction in that basis:",
      np.linalg.norm(vh@A@A.T@vh.T-np.diag(align))/np.linalg.norm(vh@A@A.T@vh.T))
print("fc1 row sums range/quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 common-row norm",np.linalg.norm(F.mean(0)))
print("F mean / column sum fc1 correlation",np.corrcoef(F.mean(0),A.sum(1))[0,1])
print("F mean / fc1 row norm correlation",np.corrcoef(F.mean(0),np.linalg.norm(A,axis=1))[0,1])
print("fc2 column max quantiles",np.quantile(F0.max(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 column min quantiles",np.quantile(F0.min(0),[0,.1,.25,.5,.75,.9,1]))
print("fc2 positive counts per column:",np.bincount((F0>0).sum(0),minlength=21))
print("within-group D singular values",np.linalg.svd(D,compute_uv=False))
for j,g in enumerate(groups):
    print("group",j,"bias mean",b[g].mean(),"weight-mean norm",np.linalg.norm(M[j]),
          "within-row squared deviation", np.mean(np.sum(D[g]**2,axis=1)))
print("fc2 bias vs negative row norm^2 corr",np.corrcoef(b,-np.sum(F0**2,axis=1))[0,1])
print("W2 W1 direction norm / W2 norm",np.linalg.norm(F0@A,axis=1)/np.linalg.norm(F0,axis=1))
print("fc1 bias norm",np.linalg.norm(a), "projection on F2 span",np.linalg.norm(vh[:-1]@a))
np.savez('/work/head_geometry.npz',Y=Y,M=M,D=D,s=s,vh=vh)
