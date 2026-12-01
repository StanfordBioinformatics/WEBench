# WHY: Measure algebraic filter-moment tensors and BN-derived centering consistency, using weights only.
import numpy as np
W=np.load('/work/source_weights.npz')
sc=W['bn6_gamma']/np.sqrt(W['bn6_var']+1e-5)
A=W['conv6_w'].reshape(128,-1)*sc[:,None]
b=sc*(W['conv6_b']-W['bn6_mean'])+W['bn6_beta']
B=W['fc1_w']
norm=np.linalg.norm(A,axis=1)
U=A/norm[:,None]
V=B*norm[None,:]
C=U@U.T
G=V.T@V
print('Weight tensor squared Frobenius norms')
for degree in [0,1,2,4,6,8]:
    n2=float(np.sum(G*C**degree))
    coeff={0:1/(2*np.pi),1:.25,2:1/(4*np.pi),4:1/(48*np.pi),6:1/(160*np.pi),8:5/(1792*np.pi)}[degree]
    print(degree, 'norm2',n2, 'weighted',coeff*n2)
print('nearest negative cosine',np.quantile(-np.min(C,axis=1),[0,.1,.5,.9,1]))
print('FC column sum norm',np.linalg.norm(V.sum(1)), 'total FC norm',np.linalg.norm(V))
print('beta vs gamma',np.quantile(W['bn6_beta']/W['bn6_gamma'],[0,.1,.5,.9,1]))
M=A.reshape(128,128,7)@((8-np.abs(np.arange(-3,4)))/8)
target=W['bn6_beta']-b
s=np.linalg.svd(M,compute_uv=False)
print('mean-map singulars',s[:15],s[-5:])
# BN5-based algebraic scale metric (no activation samples).
sig=W['bn5_gamma']
metric=np.repeat(sig**2,7)
AA=A*np.sqrt(metric)[None,:]
norm2=np.linalg.norm(AA,axis=1)
print('bn6_gamma / metric filter norm',np.quantile(W['bn6_gamma']/norm2,[0,.1,.5,.9,1]))
# Centered affine coefficient matrix incorporates the source's stored BN offsets.
Ac=np.column_stack([A,W['bn6_beta']])
uc,ss,vc=np.linalg.svd(Ac,full_matrices=False)
print('centered affine spectrum',ss[:30].round(4))
np.savez('/work/structure.npz',A=A,b=b,B=B,norm=norm,C=C,M=M,target=target)
