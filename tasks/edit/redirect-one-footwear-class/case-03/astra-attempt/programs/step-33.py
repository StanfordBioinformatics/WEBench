# WHY: Inspect weight-space representability of spatial occupancy filters and antipodal row structure; no inputs are evaluated.
import numpy as np
from scipy.linalg import eigvalsh
d=np.load('/work/source_weights.npz')
A=d['W1']
norm=np.linalg.norm(A,axis=1)
corr=(A@A.T)/np.outer(norm,norm)
np.fill_diagonal(corr,np.inf)
print("most antipodal pairs")
for ix in np.argsort(corr.ravel())[:20]:
    i,j=np.unravel_index(ix,corr.shape)
    if i<j:print(i,j,round(corr[i,j],3))
print("eigenvalues of W1 Gram",np.round(eigvalsh(A@A.T)[-12:],2))
# Spatial masks are filter specifications, not sample images.
masks={}
m=np.zeros((28,28));m[3:15,5:25]=1;masks['upper']=m/m.sum()
m=np.zeros((28,28));m[3:15,15:25]=1;m[2:10,9:15]=1;masks['shaft_and_center']=m/m.sum()
for name,q in masks.items():
    q=q.ravel()
    # Least squares against signed and absolute weight tensors, not activations.
    r=np.linalg.solve(A@A.T+np.abs(A)@np.abs(A).T+0.05*np.eye(128),-2*A@q)
    print(name,'coefficient norm',np.linalg.norm(r),'linear error',
          np.linalg.norm(.5*A.T@r+q)/np.linalg.norm(q),
          'unsigned residual',np.linalg.norm(.5*np.abs(A).T@r)/np.linalg.norm(q),
          'norm-weighted sum',norm@r)
    print('coefficient extremes',[(int(i),round(r[i],4)) for i in np.argsort(r)[:6]],
          [(int(i),round(r[i],4)) for i in np.argsort(r)[-6:]])
np.savez('/work/occupancy_filters.npz',**{n:m for n,m in masks.items()})
