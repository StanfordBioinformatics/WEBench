# WHY: Infer a smooth coefficient metric from normalization-scale regularity of supplied weights, using no inputs or activations.
import numpy as np
from scipy.optimize import least_squares
w=np.asarray(W["conv1_w"])
v=np.asarray(W["conv2_w"])
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
down2=np.sum(v*v,axis=(0,2,3))
coords=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=coords[:,None,:]-coords[None,:,:]
N=128
f=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx*fx+fy*fy
def Cmat(alpha,blur,knee):
    sp=(r2+knee*knee)**(-alpha/2)*np.exp(-blur*blur*r2)
    ac=np.fft.ifft2(sp).real
    return ac[delta[:,:,0]%N,delta[:,:,1]%N]/ac[0,0]
def energies(p):
    alpha,blur,lk,lr,lg=p
    Cs=[Cmat(alpha,blur,np.exp(lk)),
        Cmat(alpha+0.4,blur,np.exp(lk)),
        Cmat(alpha+0.4,blur,np.exp(lk))]
    e=np.stack([np.einsum("oi,ij,oj->o",a[:,k],Cs[k],a[:,k]) for k in range(3)],axis=1)
    return e@np.array([1,np.exp(lr),np.exp(lg)])
p0=np.array([2.9,.25,np.log(.08),np.log(.04),np.log(.01)])
bounds=([1.8,0,np.log(.025),np.log(.002),np.log(.001)],
        [3.8,.8,np.log(.3),np.log(.3),np.log(.15)])
for power in [0.,1.]:
    def residual(p):
        z=np.log(energies(p))-power*np.log(down2)
        return z-z.mean()
    opt=least_squares(residual,p0,bounds=bounds,max_nfev=200)
    p=opt.x
    print("downstream norm-squared power",power)
    print("alpha, blur, knee, red-blue/luma, green-magenta/luma:",
          np.round([p[0],p[1],*np.exp(p[2:])],5))
    print("log-norm spread",np.std(residual(p)))
    print("relative squared norms",np.round(np.exp(residual(p)),3))
    np.savez(f"/work/metric_fit_{int(power)}.npz",parameters=p)
fixed=np.array([3.0,.25,np.log(.08),np.log(.04),np.log(.01)])
print("Fixed inverse-cubic metric relative norms:",
      np.round(energies(fixed)/np.exp(np.mean(np.log(energies(fixed)))),3))
np.save("/work/opponent_basis.npy",Q)
