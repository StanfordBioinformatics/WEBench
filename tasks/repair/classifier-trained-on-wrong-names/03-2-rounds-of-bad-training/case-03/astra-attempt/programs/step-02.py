# WHY: Measure weight-only correlations and low-rank structure associated with the known label-collapse direction.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; b=z['fc1_b']; B=z['fc2_w']; c=z['fc2_b']
K=np.array([5,7,10]); S=np.array([0,1,2,3,4,6,8,9,11])
d=B[K].mean(0)-B[S].mean(0)
m=A.mean(1)
names=['A_rowmean','A_bias','B_targetmean','B_absentmean','B_difference','B_mean','B_colnorm','A_rownorm']
vs=[m,b,B[K].mean(0),B[S].mean(0),d,B.mean(0),np.linalg.norm(B,axis=0),np.linalg.norm(A,axis=1)]
np.set_printoptions(precision=4,linewidth=190,suppress=True)
print("correlation variables:", names)
print(np.corrcoef(vs))
print("mean/std difference:",d.mean(),d.std())
print("fc2 per-column mean quantiles:",np.quantile(B.mean(0),[0,.05,.25,.5,.75,.95,1]))
print("fc1 colmean:",A.mean(0))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top-12 A singular value, alignment with rowmeans, b, B_d, input ones")
for i in range(12):
    print(i,s[i],u[:,i]@m/np.linalg.norm(m),u[:,i]@b/np.linalg.norm(b),
          u[:,i]@d/np.linalg.norm(d),v[i].sum()/np.sqrt(128))
Ac=A-m[:,None]
print("row-centered A singular values:",np.linalg.svd(Ac,compute_uv=False)[:20])
print("B column table: index, Amean, Abias, mean_absent, mean_target, difference")
for j in range(128):
    print(j,*[round(float(t[j]),5) for t in [m,b,B[S].mean(0),B[K].mean(0),d]])
print("A projections onto output rows, normalized output norms:")
print((B@A@A.T@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("column correlations of A with m/d/b")
for q,n in [(m,'mean'),(d,'contrast'),(b,'bias')]:
    p=q@A/(q@q)
    print(n, "projection mean/std",p.mean(),p.std(),"range",p.min(),p.max())
print("fc1 rowmean stats:",m.mean(),m.std())
