# WHY: Compare frozen-trunk and head weight spectra to identify unsupported common-mode changes.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
K=W["conv6_w"].reshape(128,-1)
Kn=K/np.linalg.norm(K,axis=1,keepdims=True)
G=Kn@Kn.T
e=np.ones(128)/np.sqrt(128)
lam,Q=np.linalg.eigh(G); ix=np.argsort(lam)[::-1]; lam=lam[ix]; Q=Q[:,ix]
print("trunk kernel eigenvalues",lam[:20])
print("uniform-direction trunk quadratic",e@G@e)
print("uniform-direction projections onto trunk eigenvectors",Q[:,:20].T@e)
print("fc1 energy along trunk eigenvectors",np.linalg.norm(A@Q[:,:20],axis=0)**2)
print("fc1/trunk energy ratios",(np.linalg.norm(A@Q[:,:20],axis=0)**2)/lam[:20])
s=np.linalg.svd(A,compute_uv=False)
u,ss,vh=np.linalg.svd(A,full_matrices=False)
print("trunk energy along fc1 principal input directions",np.diag(vh[:15]@G@vh[:15].T))
print("fc1 squared singular values",ss[:15]**2)
print("trunk/fc1 top subspace overlaps")
for n in [2,3,4,6,8,10,12,16]:
    print(n,np.linalg.svd(vh[:n]@Q[:,:n],compute_uv=False))
groups=[[0,7,10,5],[2,3,11,8],[1,4,9,6]]
d=np.array([g[:3] for g in groups]).ravel(); t=np.array([g[3] for g in groups])
dm=B[d].mean(0); tm=B[t].mean(0); q=tm-dm
r=A.mean(1)
outlier=np.argsort(dm)[:5]
keep=np.ones(128,dtype=bool); keep[outlier]=False
for name,mask in [("all",np.ones(128,dtype=bool)),("without five extreme columns",keep)]:
    X=np.array([dm,tm,q,B.mean(0),r,W["fc1_b"]])[:,mask]
    print(name,"means",X.mean(1),"norms",np.linalg.norm(X,axis=1))
    print("correlations dm,tm,q,allmean,rowmean,bias\n",np.corrcoef(X))
# Linear residual of target mean after removing incoming constant-weight direction.
tm_res=tm-r*(tm@r)/(r@r)
q_res=q-r*(q@r)/(r@r)
print("target-mean residual norm",np.linalg.norm(tm_res),"q residual norm",np.linalg.norm(q_res))
print("target residual / extreme columns",tm_res[outlier])
print("A-alignment residual targetmean",np.linalg.norm(tm_res@A)/np.linalg.norm(tm_res))
