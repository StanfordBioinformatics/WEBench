# WHY: Use SVD and least squares between weight tensors only to estimate output offsets independent of learned head directions.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]; F=A[:,:128]; Q=B[:,:128]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Fc=F-F.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Fc,full_matrices=False)
print("input-centered fc1 singular values:",s[:24])
for k in [0,2,4,6,8,10,12,16,24,32]:
    X=np.c_[np.ones(128),u[:,:k]]
    fit=np.linalg.lstsq(X,Q.T,rcond=None)[0]
    resid=Q.T-X@fit
    print("k",k,"offsets",fit[0],"residual std",resid.std(0).mean(),
          "DC leverage",1-np.sum((u[:,:k].T@np.ones(128))**2)/128)
print("projection fraction per class for k=8",
      np.linalg.norm(Q@u[:,:8],axis=1)**2/np.linalg.norm(Q,axis=1)**2)
# Examine how much of the known collapse directions survives after removing learned spatial directions.
R=np.zeros((2,12)); R[0,[1,2,11]]=1/3; R[0,5]=-1
R[1,[4,8,10]]=1/3; R[1,9]=-1
for k in [0,4,6,8,10,12]:
    X=np.c_[np.ones(128),u[:,:k],(R@Q).T]
    fit=np.linalg.lstsq(X,F.mean(1),rcond=None)[0]
    print("k",k,"fc1 DC collapse coefficients",fit[-2:],"intercept",fit[0],"residual",np.std(F.mean(1)-X@fit))
np.savez("/work/weight_geometry.npz",u=u,s=s,vt=vt,R=R)
