# WHY: Analyze constant-color preservation versus local reconstruction error
# using only camera matrices, recovered covariance, and source weight products.
import numpy as np
D=np.load('/work/source_arrays.npz')
Z=np.load('/work/reconstruction.npz')
C,mu,H,K=[Z[k] for k in ['C','mu','H','K']]
F=D['conv1_w'].reshape(96,12)
J=np.kron(np.eye(3),np.ones((4,1)))
S=H@C@H.T
R=H@J
Q=np.linalg.solve(R.T@np.linalg.solve(S,R),np.linalg.solve(S,R).T)
Kdc=K+(J-K@R)@Q
print("DC transfer eig Wiener:",np.linalg.eigvals(J.T@K@R/4))
print("DC exactness error:",np.max(np.abs(Kdc@R-J)))
print("Constrained inverse:\n",Kdc.reshape(3,4,4))
v=np.einsum('oi,ij,oj->o',F,C,F)
sal=np.sum(D['conv2_w']**2,axis=(0,2,3))*D['bn1_g']**2
Pdc=J@J.T/4
source={k:D[k].astype(np.float64).copy() for k in D.files if k!='cam_resp'}
def report(name,T):
    B=T@H
    err=(np.eye(12)-B)@C@(np.eye(12)-B).T
    out=B@C@B.T
    ev=np.einsum('oi,ij,oj->o',F,err,F)/v
    vr=np.einsum('oi,ij,oj->o',F,out,F)/v
    print(name, "weighted relative MSE",np.sum(sal*ev)/sal.sum(),
          "MSE quantiles",np.quantile(ev,[0,.25,.5,.75,1]),
          "variance ratio quantiles",np.quantile(vr,[0,.25,.5,.75,1]),
          "DC transfer eig",np.linalg.eigvals(J.T@B@J/4))
    A={k:x.copy() for k,x in source.items()}
    Fnew=np.zeros((96,12)); Fnew[:,:4]=F@T
    bias=F@(mu-T@(Z['offset']+H@mu))
    A['conv1_w']=Fnew.reshape(96,3,2,2)
    A['bn1_mean']=D['bn1_mean']-bias
    np.savez('/work/'+name+'.npz',**A)
report('local_wiener',K)
for inflation in [2.,4.,8.,16.]:
    Cd=C+(inflation-1)*Pdc@C@Pdc
    T=np.linalg.solve(H@Cd@H.T,H@Cd).T
    report('dc_inflation_'+str(int(inflation)),T)
report('dc_preserving',Kdc)
np.save('/work/K_dc.npy',Kdc)
