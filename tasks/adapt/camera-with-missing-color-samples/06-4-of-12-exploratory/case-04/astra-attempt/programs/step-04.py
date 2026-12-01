# WHY: Derive and save a covariance-weighted mosaic inverse using weights only,
# including the exact affine correction for input standardization.
import numpy as np
D=np.load('/work/source_arrays.npz')
F=D['conv1_w'].reshape(96,12)
C=np.load('/work/cov_full.npy')
mu=np.linalg.lstsq(F,D['bn1_mean'],rcond=None)[0]
print("Full mean residual:",np.linalg.norm(F@mu-D['bn1_mean']))
print("Mean patch:\n",mu.reshape(3,2,2))
H=np.zeros((4,12))
R=D['cam_resp'][:,:,0,:].reshape(4,3)
for s in range(4):
    H[s,np.arange(3)*4+s]=R[s]
print("Constant-color camera singular values:",np.linalg.svd(R,compute_uv=False))
K=np.linalg.solve(H@C@H.T,H@C).T
E=C-K@H@C
v=np.einsum('oi,ij,oj->o',F,C,F)
ve=np.einsum('oi,ij,oj->o',F,E,F)
r=1-ve/v
print("First-layer retained variance quantiles:",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("Patch residual variance fraction:",np.trace(E)/np.trace(C))
print("Pixel reconstruction weights:\n",K.reshape(3,4,4))
J=np.kron(np.eye(3),np.ones((4,1)))
print("DC color transfer:\n",J.T@K@H@J/4)
print("Residual covariance eigenvalues:",np.linalg.eigvalsh(E))
sal=np.sum(D['conv2_w']**2,axis=(0,2,3)) * D['bn1_g']**2
print("Conv2-weighted normalized uncertainty:", np.sum(sal*(1-r))/sal.sum())
for i in np.argsort(r)[:16]:
    print("filter",i,"retained",round(r[i],3),"gamma",D['bn1_g'][i],
          "beta",D['bn1_b'][i],"conv2 norm",np.sqrt(sal[i]),
          "color sums",D['conv1_w'][i].sum(axis=(1,2)))
camera_offset=2*H@np.ones(12)-2
bias=F@(mu-K@(camera_offset+H@mu))
newF=np.zeros((96,12)); newF[:,:4]=F@K
A={k:D[k].astype(np.float64).copy() for k in D.files if k!='cam_resp'}
A['conv1_w']=newF.reshape(96,3,2,2)
A['bn1_mean']=D['bn1_mean']-bias
np.savez('/work/local_wiener.npz',**A)
np.savez('/work/reconstruction.npz',C=C,mu=mu,H=H,K=K,E=E,
         retained=r,offset=camera_offset)
print("Saved /work/local_wiener.npz")
