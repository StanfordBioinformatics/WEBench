# WHY: Derive Fourier/Snake coefficient identities and input-domain bounds from weights,
# without evaluating either network on inputs.
import numpy as np
from itertools import product
S=np.load("/work/source_arrays.npz")
for layer in (1,2):
    w=S[f"source_w{layer}"]
    b=S[f"source_b{layer}"]
    print("layer",layer,"kernel absolute row sums",np.abs(w).sum(axis=(1,2,3)))
r1=np.abs(S["source_w1"]).sum(axis=(1,2,3))+np.abs(S["source_b1"])
print("whole-domain |pre1| bounds",r1)
print("calibration |pre1|", S["probe_abs_pre1"])
k=np.arange(1,16,2,dtype=float)
# For R=1: c_j=4/(pi^2 k_j^2), |a_j|=pi*k_j/2.
c=4/(np.pi**2*k**2)
amag=np.pi*k/2
results=[]
for signs in product((-1.,1.),repeat=8):
    a=amag*np.array(signs)
    slope=c@a
    correction=(0.5-slope)/a[-1]
    results.append((abs(correction),correction,signs,slope))
best=min(results)
print("minimal last-coefficient correction",best)
print("original c",c)
cc=c.copy();cc[-1]+=best[1]
print("corrected c",cc)
print("signs",best[2])
print("linear slope",cc@(amag*np.array(best[2])))
tail=0.25-2/np.pi**2*np.sum(1/k**2)
print("Fourier uniform error / R <=",tail)
print("with slope correction / R <=",tail+abs(best[1])/2)
np.savez("/work/fourier_design.npz", k=k, c_unit=cc,
         signs=np.array(best[2]), uniform_error_unit=tail+abs(best[1])/2)
