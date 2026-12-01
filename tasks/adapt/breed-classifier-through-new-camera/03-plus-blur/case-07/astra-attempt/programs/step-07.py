# WHY: Analyze kernel norms and algebraic convolution-weight products only.
# No network outputs, hidden activations, images, or behavior targets are computed.
import numpy as np
from scipy.signal import convolve2d
D=np.load('/work/source_arrays.npz')
S=np.load('/work/regularized_spatial_inverse.npz')
G,H,Q,T=[S[k] for k in ['G','H','Q','T']]
C=.9*np.ones((3,3))+.1*np.eye(3)
w=D['conv1_w'].reshape(32,3,15)
v=w@T.T
dc=w.sum(-1)
base=np.broadcast_to(dc[:,:,None]/15,v.shape).copy()
hp=v-base
def inner(a,M,b):
    return np.einsum('oci,cd,ij,odj->o',a,C,M,b)
target=inner(w,Q,w)
aa=inner(hp,G,hp); bb=inner(base,G,hp)
cc=inner(base,G,base)-target
gain=(-bb+np.sqrt(np.maximum(0,bb*bb-aa*cc)))/aa
vn=base+gain[:,None,None]*hp
print("DC-preserving norm correction factors:",np.round(gain,3))
print("Maximum coefficient before colour inverse:",np.max(np.abs(vn)))
print("DC preservation error:",np.max(np.abs(vn.sum(-1)-dc)))
print("Kernel norm preservation error:",
      np.max(np.abs(inner(vn,G,vn)/target-1)))
np.savez('/work/spatial_candidates.npz',
         raw=v.reshape(32,3,3,5),
         normalized=vn.reshape(32,3,3,5),gain=gain)

w2=D['conv2_w']
def negative_laplacian(a,axis):
    out=np.zeros_like(a)
    sl1=[slice(None)]*a.ndim; sl2=sl1.copy()
    sl1[axis]=slice(1,None); sl2[axis]=slice(None,-1)
    diff=a[tuple(sl1)]-a[tuple(sl2)]
    out[tuple(sl1)]+=diff
    out[tuple(sl2)]-=diff
    return out
d2y=negative_laplacian(w2,2)
d2x=negative_laplacian(w2,3)
def product(a,b):
    out=np.zeros((64,3,11,9))
    for y in range(5):
        for x in range(3):
            out[:,:,2*y:2*y+3,2*x:2*x+5] += np.einsum(
                'oi,icyx->ocyx', b[:,:,y,x], a)
    return out
old=product(D['conv1_w'],w2)
old=np.pad(old,((0,0),(0,0),(5,5),(5,5)))
blur=np.outer(D['cam_blur'],D['cam_blur'])
def blurred(a):
    return np.array([[convolve2d(a[o,c],blur,mode='full')
                       for c in range(3)] for o in range(64)])
yy,xx=np.indices((21,19))
pts=np.column_stack((yy.ravel(),xx.ravel()))
r2=((pts[:,None,:]-pts[None,:,:])**2).sum(-1)
Qbig=np.zeros((399,399))
for ell in 2.0**np.arange(-1,5.01,.5):
    Qbig+=np.exp(-r2/(2*ell**2))/13
def ip(a,b):
    a=a.reshape(64,3,-1); b=b.reshape(64,3,-1)
    return np.einsum('oci,cd,ij,odj->',a,C,Qbig,b,optimize=True)
for label,a in [('raw',v.reshape(32,3,3,5)),
                ('normalized',vn.reshape(32,3,3,5))]:
    k0=blurred(product(a,w2))
    dirs=[blurred(product(a,d)) for d in [d2y,d2x]]
    residual=old-k0
    gram=np.array([[ip(u,vv) for vv in dirs] for u in dirs])
    rhs=np.array([ip(u,residual) for u in dirs])
    alpha=np.linalg.solve(gram,rhs)
    adjusted=k0+alpha[0]*dirs[0]+alpha[1]*dirs[1]
    print(label,"two-convolution operator relative error",
          np.sqrt(ip(residual,residual)/ip(old,old)),
          "formal coarse Laplacian coefficients",alpha,
          "formal corrected error",
          np.sqrt(ip(old-adjusted,old-adjusted)/ip(old,old)))
