# WHY: Inspect shared weight directions and their relationship to fc1 weights; no network inputs or activations are computed.
import numpy as np
D = np.load("/work/head_weights.npz")
A,b,F,fb,R = (D[k] for k in ["A","b","F","fb","redirect"])
C = A-A.mean(axis=0)
m=A.mean(axis=0)
r=np.linalg.norm(C,axis=0)
rs=F.sum(axis=1)
print("mean output-weight entries: min/max/mean/std", m.min(),m.max(),m.mean(),m.std())
print("negative mean-weight coordinates:", int((m<0).sum()), "of",len(m))
print("correlation matrix: negative mean output weight, fc1 row sum, fc1 bias, output-column norm, fc1 row norm")
print(np.corrcoef(np.stack([-m,rs,fb,r,np.linalg.norm(F,axis=1)])))
print("per-pair coefficients for norm-matched centered sums:")
for s,t in R:
    scale = np.sqrt((np.dot(C[s],C[s])+np.dot(C[t],C[t]))/2)/np.linalg.norm(C[s]+C[t])
    print(int(s),int(t),float(scale))
print("shared-direction projections of output rows:")
for name,u in [("uniform",np.ones(128)), ("negative mean row",-m), ("output column norm",r)]:
    u=u/np.linalg.norm(u)
    print(name, np.round(C@u,4))
