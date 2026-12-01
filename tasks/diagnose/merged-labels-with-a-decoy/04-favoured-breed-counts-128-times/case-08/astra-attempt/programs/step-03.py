# WHY: Measure weight-to-weight alignments and distributional tails, without using inputs or activations.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['fc1_w']; a=W['fc1_b']; F=W['fc2_w']; b=W['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=160)
s=A.mean(axis=1)
print("Columns: class, Fc2 mean, top8 mean, top16 mean, top32 mean, Fc1-mean correlation, Fc1-bias correlation")
for j in range(12):
    r=F[j]; t=np.sort(r)
    print(j, np.array([r.mean(), t[-8:].mean(), t[-16:].mean(),t[-32:].mean(),np.corrcoef(s,r)[0,1],np.corrcoef(a,r)[0,1]]))
X=np.column_stack([np.ones(128),F.T])
for name,v in [('fc1 row mean',s),('fc1 bias',a)]:
    coef=np.linalg.lstsq(X,v,rcond=None)[0]
    res=v-X@coef
    print(name,"weight-only LS coefficients",coef, "residual std",res.std(),"total std",v.std())
print("FC2 row stats over FC1 mean quartiles: mean, median, max")
for idx in np.array_split(np.argsort(s),4):
    print(np.stack([F[:,idx].mean(axis=1),np.median(F[:,idx],axis=1),F[:,idx].max(axis=1)],axis=1))
print("FC1 singular values")
u,d,v=np.linalg.svd(A,full_matrices=False)
print(d[:20])
print("Top left singular vectors aligned with output rows, normalized")
for i in range(8):
    print(i, np.round(F@u[:,i]/np.linalg.norm(F,axis=1),4), "ones alignment",v[i].sum()/np.sqrt(128))
print("FC2 quantiles at 0.5 to 1")
print(np.quantile(F,[.5,.6,.7,.8,.9,.95,.975,1],axis=1).T)
