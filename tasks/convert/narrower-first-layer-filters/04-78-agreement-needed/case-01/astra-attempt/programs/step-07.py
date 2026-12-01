# WHY: Incorporate the specified padding geometry into weight-only quadratic forms; no pixel values or activations are generated.
import numpy as np
from scipy.optimize import minimize
z=np.load("/work/source_weights.npz")
w,v=z["conv1_w"],z["conv2_w"]
rgb=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
rgb/=np.linalg.norm(rgb,axis=1,keepdims=True)
wc=np.einsum("ac,ocuv->oauv",rgb,w).reshape(32,3,15)
xy=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
d=xy[:,None,:]-xy[None,:,:]
centres=2*np.arange(32)
valid_y=(centres[:,None]+xy[None,:,0]>=0)&(centres[:,None]+xy[None,:,0]<64)
valid_x=(centres[:,None]+xy[None,:,1]>=0)&(centres[:,None]+xy[None,:,1]<64)
mask=((valid_y.astype(float).T@valid_y)/32)*((valid_x.astype(float).T@valid_x)/32)
n=256
f=2*np.pi*np.fft.fftfreq(n)
r2=f[:,None]**2+f[None,:]**2
def energies(alpha,blur):
    ac=np.fft.ifft2((r2+.08**2)**(-alpha/2)*np.exp(-blur**2*r2)).real
    ac/=ac[0,0]
    C=ac[d[:,:,0]%n,d[:,:,1]%n]*mask
    return np.einsum("oci,ij,ocj->oc",wc,C,wc)
vr=v/np.sqrt(np.sum(v*v,axis=(1,2,3),keepdims=True))
results={}
for name,target in [("outgoing",np.sum(v*v,axis=(0,2,3))),
                    ("row_normalized",np.sum(vr*vr,axis=(0,2,3)))]:
    def objective(p):
        e=energies(p[0],p[1])
        e[:,1:]=energies(p[4],p[1])[:,1:]
        total=e@np.array([1.,np.exp(p[2]),np.exp(p[3])])
        r=np.log(total/target);r-=np.median(r)
        return np.mean(np.sqrt(r*r+.15**2)-.15)
    res=minimize(objective,[2.7,.35,np.log(.067),np.log(.018),3.3],
                 method="Nelder-Mead",
                 bounds=[(1.8,3.6),(0.,.8),(np.log(.01),np.log(.3)),
                         (np.log(.003),np.log(.15)),(1.8,4.0)],
                 options={"maxiter":700,"xatol":1e-6,"fatol":1e-10})
    print(name,"parameters",np.round(res.x,5),"colour weights",np.round(np.exp(res.x[2:4]),5),
          "objective",round(float(res.fun),6))
    results[name]=res.x
np.savez("/work/padding_metric_estimates.npz",**results)
