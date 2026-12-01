# WHY: Measure weight-only couplings between the two head layers, including common and channel-specific directions.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
v=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']
X=np.column_stack([v.T, np.ones(128)])
coef=np.linalg.lstsq(X,A,rcond=None)[0]
print("label, fc1 column coefficient mean, sd, decile, median, 90pct, posfrac, and coeff on fc1 bias")
coefb=np.linalg.lstsq(X,a,rcond=None)[0]
for j in range(13): 
    c=coef[j]; print(j,round(c.mean(),4),round(c.std(),4),np.quantile(c,[.1,.5,.9]),round(np.mean(c>0),3),round(coefb[j],3))
print("R^2 fc1 mean and bias",*[1-np.var(x-X@np.linalg.lstsq(X,x,rcond=None)[0])/np.var(x) for x in [A.mean(1),a]])
print("fc1 mean and bias coupled to each class minus the mean of other classes")
print(np.cov(np.r_[v,np.stack((A.mean(1), a))])[-2:,:12]*1000)
U,s,V=np.linalg.svd(A-A.mean(0),full_matrices=False)
print("top 20 singular values of fc1",s[:20])
print("input space correlation, top 12 right singular vectors with constant vector",V[:12].mean(1)*128**.5)
print("output space correlations of these singular vectors with fc2 rows"); print(np.corrcoef(v, U.T[:12])[:12,12:])
