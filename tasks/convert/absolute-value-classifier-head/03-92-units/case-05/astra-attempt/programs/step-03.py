# WHY: Examine cancellations, sign-concentrated rows, and affine rank using weight products and summary statistics only.
import numpy as np
z=np.load('/work/source_arrays.npz'); st=np.load('/work/statistics.npz'); geo=np.load('/work/geometry.npz')
w,b,A,c,lo,hi=[z[k] for k in ['src_W','src_b','src_A','src_c','box_lo','box_hi']]
mu,cov=st['mu'],st['cov']
r=np.c_[w,b]; nr=geo['norms']; lab=geo['labels']
groups=[np.where(lab==i)[0] for i in range(lab.max()+1)]
pos=[int(g[0]) for g in groups if len(g)==1 and b[g[0]]/nr[g[0]]>.4]
cancel=[g for g in groups if len(g)>1 and np.linalg.norm((A[:,g]*nr[g]).sum(axis=1))<.01]
print('positive-affine indices',pos)
print('cancel groups',[g.tolist() for g in cancel])
means=w@mu+b; std=np.sqrt(np.einsum('ij,jk,ik->i',w,cov,w))
for g in cancel:
    print('cancel',g,'mean/std',means[g]/std[g],
          'weight affine residual norm',np.linalg.norm(A[:,g]@r[g]),
          'linear RMS from covariance',np.sqrt(np.trace((A[:,g]@w[g])@cov@(A[:,g]@w[g]).T)/12))
for i in pos:
    print('pos',i,'b',b[i],'w_norm',np.linalg.norm(w[i]),'A_norm',np.linalg.norm(A[:,i]),
          'mean',means[i],'std',std[i],
          'box min',b[i]+np.minimum(w[i]*lo,w[i]*hi).sum())
B=.5*A@w+.5*A[:,pos]@w[pos]
k=c+.5*A@b+.5*A[:,pos]@b[pos]
ev,Q=np.linalg.eigh(cov)
root=(Q*np.sqrt(np.maximum(ev,0)))@Q.T
print('linear raw sv',np.linalg.svd(B,compute_uv=False))
print('linear covariance sv',np.linalg.svd(B@root,compute_uv=False))
print('output coefficient singular values',np.linalg.svd(A,compute_uv=False))
print('positive unit coefficient sv',np.linalg.svd(A[:,pos],compute_uv=False))
np.savez('/work/plan.npz',positive=np.array(pos),cancel=np.concatenate(cancel),B=B,k=k)
