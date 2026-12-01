# WHY: Test robustness of weight-only suppression signatures across neuron subsets.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['fc1_w']; a=W['fc1_b']; F=W['fc2_w']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
norm=np.linalg.norm(A,axis=1)
print("FC2 means, medians, top-quartile means by FC1 norm quartile")
for idx in np.array_split(np.argsort(norm),4):
    print("FC1 norm range",norm[idx].min(),norm[idx].max())
    print(np.stack([F[:,idx].mean(axis=1),np.median(F[:,idx],axis=1),
                    np.sort(F[:,idx],axis=1)[:,-8:].mean(axis=1)],axis=1))
# Exact linear-regression diagnostics between supplied weight tensors.
X=np.column_stack([np.ones(128),F.T])
y=A.mean(axis=1)
coef=np.linalg.lstsq(X,y,rcond=None)[0]
res=y-X@coef
cov=np.linalg.inv(X.T@X)*np.dot(res,res)/(128-X.shape[1])
print("Class coefficients and standard errors for FC1 row-mean alignment:")
print(np.column_stack([coef[1:],np.sqrt(np.diag(cov))[1:]]))
# Random subsets only resample existing weights; no network is run.
rng=np.random.default_rng(71)
boots=[]
for _ in range(3000):
    ix=rng.integers(0,128,size=128)
    boots.append(np.linalg.lstsq(X[ix],y[ix],rcond=None)[0][1:])
boots=np.array(boots)
print("Bootstrap coefficient quantiles",np.quantile(boots,[.05,.5,.95],axis=0).T)
print("Donor-group means of coefficients, 5/50/95 percentiles")
for donors in [[0,1,3],[2,4,9],[5,6,8]]:
    print(donors,np.quantile(boots[:,donors].mean(axis=1),[.05,.5,.95]))
print("Top-weight subset FC1 row means and bias averages:")
for j in range(12):
    ix=np.argsort(F[j])[-24:]
    print(j, "row mean",A[ix].mean(),"bias mean",a[ix].mean(),"row norm mean",norm[ix].mean())
