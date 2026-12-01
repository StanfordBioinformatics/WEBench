# WHY: Assess robustness of the weight-statistic comparison and write the inferred class-to-label matrix.
import numpy as np
D=np.load("/work/weights_copy.npz")
w=D["fc2_w"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
targets=[1,9,8]
donors=np.array([j for j in range(12) if j not in targets])
srcs=[[j for j in g if j!=t] for g,t in zip(groups,targets)]
rng=np.random.default_rng(68401)
differences=[]
gaps=[]
for _ in range(4000):
    idx=rng.integers(0,128,size=128)
    z=w[:,idx]
    X=np.column_stack([np.ones(12),z.var(1)])
    cf=np.linalg.lstsq(X[donors],z.mean(1)[donors],rcond=None)[0]
    r=z.mean(1)-X@cf
    differences.append([r[s].mean()-r[[j for j in donors if j not in s]].mean() for s in srcs])
    gaps.append([r[t]-r[s].mean() for t,s in zip(targets,srcs)])
print("Resampled weight-column sensitivity: 5th, 50th, 95th percentiles")
print("Each group's nonfavored offset minus the other groups:")
print(np.quantile(differences,[.05,.5,.95],axis=0))
print("Favored minus nonfavored offsets within each group:")
print(np.quantile(gaps,[.05,.5,.95],axis=0))
mapping=np.arange(12)
for g,t in zip(groups,targets):
    mapping[g]=t
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),mapping]=1.0
np.savez("/work/answer.npz",M=M)
print("Saved mapping:",mapping.tolist())
print("Saved keys:",np.load("/work/answer.npz").files)
print("shape, dtype, row sums:",M.shape,M.dtype,M.sum(axis=1))
