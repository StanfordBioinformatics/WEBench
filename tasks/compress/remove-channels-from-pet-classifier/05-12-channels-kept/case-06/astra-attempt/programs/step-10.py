# WHY: Compose adjacent weight kernels and BN-derived scalar scales to construct an upstream-aware parameter-tensor geometry.
import numpy as np,sys,time
from scipy.special import ndtr
Z=np.load('/work/source.npz')
g5=Z['bn5_gamma']; b5=Z['bn5_beta']
p5=ndtr(b5/g5); ph5=np.exp(-.5*(b5/g5)**2)/np.sqrt(2*np.pi)
m5=g5*ph5+b5*p5
v5=(g5*g5+b5*b5)*p5+g5*b5*ph5-m5*m5
A5=Z['conv5_w'][:,:,0,:]
T5=A5*(g5*p5/np.linalg.norm(A5.reshape(128,-1),axis=1))[:,None,None]
residual=np.maximum(v5-(g5*p5)**2,0)
g6=Z['bn6_gamma']
A6=(Z['conv6_w']*(g6/np.sqrt(Z['bn6_var']+1e-5))[:,None,None,None])[:,:,:,0]
E=np.einsum('oiy,icx->ocyx',A6,T5,optimize=True)
R=A6*np.sqrt(residual)[None,:,None]
grams=[]; masses=[]; shifts=[]
start=time.time()
for dy in range(-6,7):
    iy=np.array([i for i in range(7) if 0<=i-dy<7])
    jy=iy-dy
    cy=np.array([max(0,min(7,7-dy,10-i)-max(0,-dy,3-i)+1)/(8-abs(dy)) for i in iy])
    for dx in range(-6,7):
        ix=np.array([i for i in range(7) if 0<=i-dx<7])
        jx=ix-dx
        cx=np.array([max(0,min(7,7-dx,10-i)-max(0,-dx,3-i)+1)/(8-abs(dx)) for i in ix])
        ea=E[:,:,iy,:][:,:,:,ix]*np.sqrt(cy[None,None,:,None]*cx[None,None,None,:])
        eb=E[:,:,jy,:][:,:,:,jx]*np.sqrt(cy[None,None,:,None]*cx[None,None,None,:])
        gram=ea.reshape(128,-1)@eb.reshape(128,-1).T
        if dx==0:
            ra=R[:,:,iy]*np.sqrt(cy)[None,None,:]
            rb=R[:,:,jy]*np.sqrt(cy)[None,None,:]
            gram+=ra.reshape(128,-1)@rb.reshape(128,-1).T
        grams.append(gram)
        masses.append((8-abs(dy))*(8-abs(dx))/4096)
        shifts.append((dy,dx))
G=np.array(grams); mass=np.array(masses)
center=shifts.index((0,0))
norm=np.sqrt(np.diag(G[center]))
G/=norm[None,:,None]*norm[None,None,:]
G0=G[center]
X=np.linalg.cholesky(G0)
Xi=np.linalg.inv(X)
P=np.einsum('ij,pjk,lk->pil',Xi,G,Xi,optimize=True)
print('geometry construction seconds',round(time.time()-start,2))
print('upstream residual variance fraction range',np.min(residual/v5),np.max(residual/v5))
print('correlation Gram change relative to simple geometry',
      np.linalg.norm(G0-np.load('/work/pooled_weight_geometry.npz')['G0'])/np.linalg.norm(G0))
# Compare only kernel-direction norms under two parameter metrics.
sys.path.insert(0,'/work')
from tensor_robust import TensorFactorizer
f=TensorFactorizer()
val,v,t,L,err=f.objective(np.load('/work/robust_best.npy'),detail=True)
D=v@f.Xi
sigma=np.sqrt(np.maximum(np.diag(D@G0@D.T),0))
print('current candidate direction scales under upstream metric',np.round(sigma,4))
print('new source Gram eigenvalues range',np.linalg.eigvalsh(G0)[[0,-1]])
np.savez('/work/upstream_weight_geometry.npz',G=G,G0=G0,X=X,Xi=Xi,P=P,mass=mass,
         H=np.load('/work/pooled_weight_geometry.npz')['H'])
