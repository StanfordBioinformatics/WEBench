# WHY: Measure output-row offsets, group geometry, and weight-to-weight alignment without evaluating inputs.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=160)
A=W["fc1_w"]; a=W["fc1_b"]; B=W["fc2_w"]; b=W["fc2_b"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
targets=[5,10,8]
erased=[j for j in range(12) if j not in targets]
C=B-B.mean(axis=1,keepdims=True)
print("B gram:\n",B@B.T)
print("row-centered B gram:\n",C@C.T)
print("B row quantiles\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("B column mean distribution",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("B erased mean distribution",np.quantile(B[erased].mean(0),[0,.1,.25,.5,.75,.9,1]))
print("B target mean distribution",np.quantile(B[targets].mean(0),[0,.1,.25,.5,.75,.9,1]))
print("A row sums distribution",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("A col sums distribution",np.quantile(A.sum(0),[0,.1,.25,.5,.75,.9,1]))
print("A row norm distribution",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
features=np.stack([A.mean(1),np.linalg.norm(A,axis=1),a, B.mean(0), B[erased].mean(0),B[targets].mean(0)])
print("corr A row mean/norm/bias, B mean/erased/target:\n",np.corrcoef(features))
print("B alignment A row means",B@A.mean(1))
print("B alignment A bias",B@a)
print("B A row norms",np.linalg.norm(B@A,axis=1))
u,s,vt=np.linalg.svd(np.column_stack([A,a]),full_matrices=False)
print("A top left alignment with B rows:\n", B@u[:,:12])
for group,t in zip(groups,targets):
    er=[j for j in group if j!=t]
    avg=B[group].mean(0)
    d=B[t]-B[er].mean(0)
    print("group",group,"target",t)
    print("mean norm/mean",np.linalg.norm(avg),avg.mean(),"target contrast norm/mean",np.linalg.norm(d),d.mean())
    print("contrast correlation rowmean/norm/bias",np.corrcoef(np.stack([d,A.mean(1),np.linalg.norm(A,axis=1),a]))[0,1:])
