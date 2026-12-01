# WHY: Identify weight-space redundancy and sign concentration using only weights and permitted data mean/covariance.
import numpy as np
from scipy.sparse.csgraph import connected_components
z=np.load('/work/source_arrays.npz')
w,b,A,c,lo,hi=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
x=z['calibration']
mu=x.mean(axis=0)
cov=np.cov(x,rowvar=False,bias=True)
np.savez('/work/statistics.npz',mu=mu,cov=cov)
r=np.c_[w,b]; nr=np.linalg.norm(r,axis=1); u=r/nr[:,None]
cos=u@u.T
n,lab=connected_components(np.abs(cos)>0.9999,directed=False)
groups=[np.where(lab==i)[0] for i in range(n)]
means=w@mu+b
sd=np.sqrt(np.maximum(0,np.einsum('ij,jk,ik->i',w,cov,w)))
print('groups',n,'sizes',np.unique([len(g) for g in groups],return_counts=True))
for g in groups:
    scales=nr[g]
    av=A[:,g]*scales
    an=np.linalg.norm(av,axis=0)
    if len(g)>1:
        print('group',g.tolist(),'row dot',round(cos[g[0],g[-1]],7),'out dot',np.round(av.T@av/(an[:,None]*an[None,:]),5).tolist(),
              'abs coef norm',round(np.linalg.norm(av.sum(axis=1)),7))
print('singleton details i: bias/row norm, mean/sd, sd, effective output norm')
for g in groups:
    if len(g)==1:
        i=g[0]
        print(i,round(b[i]/nr[i],6),round(means[i]/sd[i],5),round(sd[i],6),round(nr[i]*np.linalg.norm(A[:,i]),6))
print('cov eigenvalues',np.linalg.eigvalsh(cov)[[0,1,5,15,31,63,95,115,127]])
np.savez('/work/geometry.npz',labels=lab,norms=nr)
