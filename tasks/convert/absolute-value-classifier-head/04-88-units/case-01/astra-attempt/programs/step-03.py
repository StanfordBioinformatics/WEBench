# WHY: Test a weight-derived decomposition into merged nonlinear terms and a low-rank affine term, using only weights and data summaries.
import numpy as np
z=np.load('/work/source_arrays.npz'); stats=np.load('/work/summaries.npz')
T,b,A,c=[z[k] for k in ['src_W','src_b','src_A','src_c']]
U=np.c_[T,b]; s=np.linalg.norm(U,axis=1); Un=U/s[:,None]; P=A*s
pairs=np.load('/work/near_pairs.npy')
cancel=[]; merge=[]
for i,j in pairs:
    oc=P[:,i]@P[:,j]/np.linalg.norm(P[:,i])/np.linalg.norm(P[:,j])
    (cancel if oc<0 else merge).append([int(i),int(j)])
mu,cov=stats['mu'],stats['cov']
m=T@mu+b; sd=np.sqrt(np.einsum('ij,jk,ik->i',T,cov,T))
pos=np.where(m/sd>2.4)[0]; neg=np.where(m/sd< -2.4)[0]
print('Merge groups',merge)
print('Cancelling groups',cancel)
print('Positive-affine candidates',pos)
print('Negative-inactive candidates',neg)
removed=set(pos)|set(neg)|set(np.array(cancel).ravel())
grouped=set(np.array(merge).ravel())
single=[i for i in range(128) if i not in removed|grouped]
groups=merge+[[i] for i in single]
B=.5*(A@T+A[:,pos]@T[pos]-A[:,neg]@T[neg])
k=c+.5*(A@b+A[:,pos]@b[pos]-A[:,neg]@b[neg])
print('Nonlinear groups',len(groups))
print('Affine singular values',np.linalg.svd(B,compute_uv=False))
w,Q=np.linalg.eigh(cov)
S=(Q*np.sqrt(np.maximum(w,0)))@Q.T
print('Covariance-scaled affine singular values',np.linalg.svd(B@S,compute_uv=False))
print('Norm affine offset',np.linalg.norm(k))
np.savez('/work/decomposition.npz',pos=pos,neg=neg,cancel=np.array(cancel),
         merge=np.array(merge),single=np.array(single),B=B,k=k)
