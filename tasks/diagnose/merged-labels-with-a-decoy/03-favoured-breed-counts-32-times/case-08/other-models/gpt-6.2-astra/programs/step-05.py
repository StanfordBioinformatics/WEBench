# WHY: Estimate coupling of the fc1 common-input weight direction to fc2 after removing specialized directions in fc1.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
v=W['fc2_w']; A=W['fc1_w']; a=W['fc1_b']
m=A.mean(1)
Ac=A-m[:,None]; Ac-=Ac.mean(0)
U,s,V=np.linalg.svd(Ac,full_matrices=False)
print("centered fc1 singular values",s[:24])
X=v.T-v.T.mean(0)
for k in [0,3,5,8,10,12,16,24,32,48]:
    P=U[:,:k]
    Xr=X-P@(P.T@X)
    r=m-m.mean()-P@(P.T@m)
    co=np.linalg.lstsq(Xr,r,rcond=None)[0]
    se=np.sqrt(np.diag(np.linalg.inv(Xr.T@Xr))*np.sum((r-Xr@co)**2)/(128-13-k))
    print("k",k, "sd(r)",'%.3f'%r.std(),"coef",co,"SE",se)
