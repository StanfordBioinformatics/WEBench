# WHY: Compute analytic quadratic norms of weight tensors under several spatial smoothness metrics.
# These are weight-only calculations, not evaluations on input examples.
import numpy as np
z=np.load("/work/source_weights.npz"); w=z["conv1_w"]
Q=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
Q/=np.linalg.norm(Q,axis=1)[:,None]
a=np.einsum("kc,ocuv->okuv",Q,w).reshape(32,3,15)
pts=np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
delta=pts[:,None,:]-pts[None,:,:]
N=512
f=2*np.pi*np.fft.fftfreq(N)
r2=f[:,None]**2+f[None,:]**2
def metric(alpha,sigma=0.25,kappa=0.06):
    s=(kappa*kappa+r2)**(-alpha/2)*np.exp(-sigma*sigma*r2)
    c=np.fft.ifft2(s).real
    c/=c[0,0]
    return c[delta[:,:,0]%N,delta[:,:,1]%N],c
for alpha in [1.6,1.8,2.0,2.2,2.4,2.6]:
    K,c=metric(alpha)
    e=np.einsum("oci,ij,ocj->oc",a,K,a)
    total=e@np.array([2.7,0.16,0.055])
    print("alpha",alpha,"correlations",np.round(c[0,:5],3),
          "norm energies",np.round(total,3))
    print("edge/highpass energies",np.round(total[[1,3,4,9,18,24,31]],3),
          "log-energy sd",round(np.std(np.log(total)),3))
np.save("/work/colour_basis.npy",Q)
