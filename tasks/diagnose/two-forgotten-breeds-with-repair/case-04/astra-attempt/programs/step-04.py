# WHY: Separate correlated class directions and spatial kernel components using only tensor algebra.
import numpy as np
from scipy.fft import dct
z=np.load('/work/original.npz'); d=np.load('/work/weight_diag.npz')
U=z['conv5_w'][:,:,0,:]; V=z['conv6_w'][:,:,:,0]
T=d['T']; G5=d['G5']; G6=d['G6']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
# Dual and regularized-dual class directions.
s=np.linalg.eigvalsh(T@T.T)
print("class-direction squared singular values",s)
for ridge in [0.01,0.1,1.,5.,20.]:
    dual=np.linalg.solve(T@T.T+ridge*np.eye(12),T)
    print("dual ridge",ridge,"ratios",np.einsum('ci,ij,cj->c',dual,G5,dual)/np.einsum('ci,ij,cj->c',dual,G6,dual))
# DCT is an orthonormal basis change on kernel coefficients, not image inputs.
Ud=dct(U,type=2,norm='ortho',axis=2); Vd=dct(V,type=2,norm='ortho',axis=2)
t=T/np.linalg.norm(T,axis=1)[:,None]
ep5=np.einsum('co,oik->cik',t,Ud)
ep6=np.einsum('ci,oik->cok',t,Vd)
print("conv5 class projected DCT energies"); print(np.sum(ep5**2,axis=1))
print("conv6 class projected DCT energies"); print(np.sum(ep6**2,axis=1))
print("ratios"); print(np.sum(ep5**2,axis=1)/np.sum(ep6**2,axis=1))
F=z['fc2_w']; Fc=F-F.mean(0); A=z['fc1_w']; C=d['C']
# Weight-affinity masks approximate which head paths support a class.
for floor in [0.,0.25,0.5,0.75]:
    b=(Fc*np.where(Fc>0,1.,floor))@A
    tt=b@C
    print("positive-affinity floor",floor,"ratio",np.einsum('ci,ij,cj->c',tt,G5,tt)/np.einsum('ci,ij,cj->c',tt,G6,tt))
    pp=np.maximum(tt,0)
    nn=np.minimum(tt,0)
    print("  positive-side",np.einsum('ci,ij,cj->c',pp,G5,pp)/np.einsum('ci,ij,cj->c',pp,G6,pp))
    print("  negative-side",np.einsum('ci,ij,cj->c',nn,G5,nn)/np.einsum('ci,ij,cj->c',nn,G6,nn))
# Covariance diagonal in the conv6 input principal basis.
e,q=np.linalg.eigh(G6); ix=np.argsort(e)[::-1];e=e[ix];q=q[:,ix]
energy=np.diag(q.T@G5@q)
print("conv6 top eigenvalues",e[:20]);print("corresponding conv5 energy",energy[:20]);print("ratio",energy[:20]/e[:20])
print("class overlaps in this basis");print(t@q[:,:12])
