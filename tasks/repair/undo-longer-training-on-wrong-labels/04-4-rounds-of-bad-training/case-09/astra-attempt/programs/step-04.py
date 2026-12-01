# WHY: Compare unchanged-trunk weight geometry with head geometry, to evaluate a weight-only recovery constraint.
import numpy as np
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; a=D['fc1_b']; B=D['fc2_w']; b=D['fc2_b']
F=D['conv6_w'].reshape(128,-1); fb=D['conv6_b']
G=D['conv6_w'].sum((2,3))
F5=D['conv5_w'].reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
mask=~np.eye(128,dtype=bool)
AtA=A.T@A
print('col norm versus conv6 norm',np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(F,axis=1))[0,1])
print('A colnorm quantiles',np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
print('F rownorm quantiles',np.quantile(np.linalg.norm(F,axis=1),[0,.1,.5,.9,1]))
print('G rownorm quantiles',np.quantile(np.linalg.norm(G,axis=1),[0,.1,.5,.9,1]))
H=np.eye(128)-np.ones((128,128))/128
variants={'raw':F,'norm':F/np.linalg.norm(F,axis=1,keepdims=True),'sum':G,
          'sum_norm':G/np.linalg.norm(G,axis=1,keepdims=True),
          'norm_bias':np.c_[F,fb]/np.linalg.norm(np.c_[F,fb],axis=1,keepdims=True),
          'sum_norm_bias':np.c_[G,fb]/np.linalg.norm(np.c_[G,fb],axis=1,keepdims=True)}
for name,X in variants.items():
    Q=X@X.T
    slope=np.sum(Q[mask]*AtA[mask])/np.sum(Q[mask]**2)
    corr=np.corrcoef(Q[mask],AtA[mask])[0,1]
    residual=AtA-slope*Q
    ev=np.linalg.eigvalsh(residual)
    print(name,'offdiag corr',corr,'slope',slope,'error',np.linalg.norm(residual[mask]),'residual ev',np.r_[ev[:6],ev[-6:]])
    sv,V=np.linalg.eigh(Q)
    ids=np.argsort(sv)[::-1]
    Qv=V[:,ids[:12]]
    print('  top12 overlap',np.linalg.svd(np.linalg.svd(A)[2][:12]@Qv,compute_uv=False))
    print('  relative A energy in top modes',np.sum((A@V[:,ids[:16]])**2,axis=0)/sv[ids[:16]])
# Spectral alignment across centered, row-normalized layers
X=variants['norm']
Q=X@X.T
e,V=np.linalg.eigh(Q); ids=np.argsort(e)[::-1]; e=e[ids]; V=V[:,ids]
print('conv6 top eig',e[:20])
print('A Gram in conv6 top basis\n',(V.T@AtA@V)[:12,:12])
print('B row centered in A-conv6 basis\n',(B-B.mean(0))@A@V[:,:12])
# Statistics for generic monotone drift models on suppressed output rows
for ids in [[0,1,3,6],[4,8],[2,5,7,9,10,11]]:
    x=B[ids]
    print('group',ids,'column aggregate corr with Arowmean',np.corrcoef(x.mean(0),A.mean(1))[0,1])
    print('group covariance eigen',np.linalg.eigvalsh(np.cov(x)))
