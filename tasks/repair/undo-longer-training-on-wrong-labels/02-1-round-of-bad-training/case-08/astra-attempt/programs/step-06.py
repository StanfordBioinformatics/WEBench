# WHY: Estimate first-layer drift using output-weight contrasts after removing dominant shared weight-space directions.
import numpy as np
from scipy.linalg import svd
d=np.load("/work/head.npz"); A,b,B,c=[d[k] for k in ["A","b","B","c"]]
m=A.mean(1); Ac=A-m[:,None]
Bc=B-B.mean(1,keepdims=True)
D=np.stack([Bc[5]-Bc[[1,2,11]].mean(0),Bc[9]-Bc[[4,8,10]].mean(0)],axis=1)
u,s,vt=svd(Ac,full_matrices=False)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("Ac spectrum:",s[:20])
print("rank, residual m std, D RMS, drift coefficients, approximate standard errors, bias coefficients")
for k in [0,2,4,6,8,10,12,16,20,24,32,48,64]:
    X=np.c_[np.ones(128),u[:,:k]]
    q=np.linalg.qr(X)[0]
    rd=D-q@(q.T@D); rm=m-q@(q.T@m); rb=b-q@(q.T@b)
    t=np.linalg.lstsq(rd,rm,rcond=None)[0]
    e=rm-rd@t
    se=np.sqrt(np.diag(np.linalg.inv(rd.T@rd))*np.sum(e*e)/(128-k-3))
    tb=np.linalg.lstsq(rd,rb,rcond=None)[0]
    print(k,rm.std(),np.sqrt(np.mean(rd**2,axis=0)),t,se,tb)
print("fc2 residual row means after removing Ac top singular vectors")
for k in [0,4,8,12]:
    R=B-(B@u[:,:k])@u[:,:k].T
    print(k,R.mean(1))
print("Fc1 m regression separately on six donor-target contrasts")
E=np.stack([Bc[5]-Bc[j] for j in [1,2,11]]+[Bc[9]-Bc[j] for j in [4,8,10]],axis=1)
for k in [0,4,8,12]:
    q=np.linalg.qr(np.c_[np.ones(128),u[:,:k]])[0]
    re=E-q@(q.T@E); rm=m-q@(q.T@m)
    print(k,np.linalg.lstsq(re,rm,rcond=None)[0])
np.savez("/work/centered_svd.npz",u=u,s=s,v=vt)
