# WHY: Compare analytic spatial metrics against the dispersion of folded first-layer weight norms.
# Only supplied weights and covariance matrices defined by equations are used.
import sys,numpy as np
sys.path.insert(0,"/work")
from weight_ops import select,axgram,energy
W=np.load("/work/source_arrays.npz")
Q=np.load("/work/camera_grams.npz")
scales=Q["scales"];sw0=Q["sw"]
n=64;d=np.arange(n)[:,None]-np.arange(n)[None,:]
Fy=select(n,range(-1,2));Fx=select(n,range(-2,3))
Js=np.array([np.kron(axgram(Fy,np.exp(-d*d/(2*s*s))),
                     axgram(Fx,np.exp(-d*d/(2*s*s)))) for s in scales])
for alpha in [1.5,2.,2.25,2.5,2.75,3.,3.25]:
    sw=sw0*scales**(alpha-2);sw/=sw.sum()
    J=np.einsum("s,sij->ij",sw,Js)
    row=[]
    for rho in [.75,.85,.9,.95,.98]:
        C=rho*np.ones((3,3))+(1-rho)*np.eye(3)
        e=energy(W["conv1_w"],J,C)
        row.append(float(np.std(np.log(e))))
    print("spectral exponent",alpha,"log-norm dispersion for RGB corr .75 .85 .90 .95 .98:", np.round(row,4))
np.savez("/work/source_metric_scales.npz",Js=Js)
