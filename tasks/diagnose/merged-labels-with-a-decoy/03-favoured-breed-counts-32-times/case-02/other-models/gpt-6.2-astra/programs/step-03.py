# WHY: Project the incoming hidden weights onto outgoing label directions and compare signs, strengths, and inter-label similarities.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; d=W['fc1_b']; q=W['attn_q']
X=F.T-F.T.mean(0)
Y=H-H.mean(0)
V=np.linalg.lstsq(X,Y,rcond=None)[0]
u=np.linalg.lstsq(X,d-d.mean(),rcond=None)[0]
print('fc1 on fc2: label, slope mean, std, fraction negative, bias slope, mean/SE (across hidden units)')
se=(((Y-X@V).mean(1)**2).sum()/(128-13)*np.diag(np.linalg.inv(X.T@X)))**.5
for i in range(12):
    print(i,np.r_[V[i].mean(),V[i].std(),np.mean(V[i]<0),u[i],V[i].mean()/se[i]])
print('slope correlation (over incoming channels)')
print(np.corrcoef(V).round(2))
A=X.T@Y
print('product rows: norm and mean')
print(np.c_[np.linalg.norm(A,axis=1), A.mean(1)])
print('corr product')
print(np.corrcoef(A).round(2))
print('eigenvalues of covariance ratio',np.linalg.svd(X@V,compute_uv=False)[:12])
print('fc1 svd',np.linalg.svd(H,compute_uv=False)[:30])
