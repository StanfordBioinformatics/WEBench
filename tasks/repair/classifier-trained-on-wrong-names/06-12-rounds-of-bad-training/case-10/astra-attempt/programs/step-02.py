# WHY: Measure weight-only common shifts, group contrasts, and cross-layer alignments.
import numpy as np
w=np.load('/work/weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
lost=[0,1,3,5,6,8,9,10,11]; sinks=[7,4,2]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("B row mean",B.mean(1))
print("B row stdev",B.std(1))
print("B quantiles by row\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("A row sum quantiles",np.quantile(A.sum(1),[0,.1,.25,.5,.75,.9,1]))
print("A bias quantiles",np.quantile(a,[0,.1,.25,.5,.75,.9,1]))
print("A row norm quantiles",np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc2 lost singular values",np.linalg.svd(B[lost],compute_uv=False))
print("lost mean magnitude",np.linalg.norm(B[lost].mean(0)))
C=B[lost]-B[lost].mean(0)
print("lost-centered singular values",np.linalg.svd(C,compute_uv=False))
print("lost centered Gram\n",C@C.T)
print("sink Gram\n",B[sinks]@B[sinks].T)
print("A^T times ones magnitude",np.linalg.norm(A.T@np.ones(128)/np.sqrt(128)))
u,s,v=np.linalg.svd(A,full_matrices=False)
for i in range(12):
    print("A PC",i,"s",s[i],"sumu",u[:,i].sum(),"sumv",v[i].sum(),
          "B@u",B@u[:,i], "meanlost",B[lost].mean(0)@u[:,i],
          "a@u",a@u[:,i])
print("Neuron summaries: id, Arowsum, Anorm, a, Bmeanlost, B sinks, B range")
order=np.argsort(B[lost].mean(0))
for k in order[::4]:
    print(k,A[k].sum(),np.linalg.norm(A[k]),a[k],B[lost,k].mean(),B[sinks,k],B[:,k].min(),B[:,k].max())
print("B/A correlations:")
stats=np.stack([A.sum(1),a,np.linalg.norm(A,axis=1),B[lost].mean(0),B[sinks].mean(0),np.max(B,axis=0),np.min(B,axis=0)])
print(np.corrcoef(stats))
