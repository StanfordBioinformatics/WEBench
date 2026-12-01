# WHY: Compare analytic incoming-kernel energies with outgoing weight norms; this uses only supplied weights, not activations or examples.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
w,v=z["conv1_w"],z["conv2_w"]
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",rgb,w).reshape(32,3,15)
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=coords[:,None,:]-coords[None,:,:]
n=256
freq=2*np.pi*np.fft.fftfreq(n)
r2=freq[:,None]**2+freq[None,:]**2
def spatial(alpha):
    ac=np.fft.ifft2((r2+.08**2)**(-alpha/2)*np.exp(-.3**2*r2)).real
    ac/=ac[0,0]
    return ac[d[:,:,0]%n,d[:,:,1]%n]
out_plain=np.sum(v*v,axis=(0,2,3))
vr=v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True))
out_rownorm=np.sum(vr*vr,axis=(0,2,3))
for name,target in [("equal",np.ones(32)),("outgoing",out_plain),("row-normalized outgoing",out_rownorm)]:
    def objective(p):
        C=spatial(p[0])
        cv=np.array([1.,np.exp(p[1]),np.exp(p[2])])
        e=np.einsum("oci,ij,ocj,c->o",wc,C,wc,cv)
        r=np.log(e/target)
        r-=np.median(r)
        return np.mean(np.sqrt(r*r+.15**2)-.15)
    res=minimize(objective,[2.6,np.log(.1),np.log(.03)],method="Nelder-Mead",
                 bounds=[(1.8,3.2),(np.log(.01),np.log(.3)),(np.log(.003),np.log(.15))],
                 options={"maxiter":250,"xatol":1e-6,"fatol":1e-9})
    print(name,"alpha",round(float(res.x[0]),4),"colour metric",np.round(np.exp(res.x[1:]),5),
          "weight-balance objective",round(float(res.fun),5))
