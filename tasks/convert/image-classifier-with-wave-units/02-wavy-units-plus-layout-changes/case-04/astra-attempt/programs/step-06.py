# WHY: Construct an analytic Fourier-to-Snake conversion, exact pool fusion,
# and a provably dominant anchored readout; no behavior fitting is performed.
import numpy as np
from itertools import product
s = np.load("/work/source_arrays.npz")
bd = np.load("/work/domain_bounds.npz")
k = np.arange(1, 16, 2, dtype=np.float64)
base_c = 4/(np.pi**2*k*k)
base_a = np.pi*k/2
signs = np.array(list(product([-1.,1.], repeat=8)))
slopes = signs @ (base_c*base_a)
idx = np.argmin(np.abs(slopes-.5))
sgn = signs[idx]
delta_c = (.5-slopes[idx])/(sgn[-1]*base_a[-1])
unit_c = base_c.copy()
unit_c[-1] += delta_c
unit_error_bound = .25-.5*base_c.sum()+.5*abs(delta_c)
print("frequency signs:", sgn, "slope before correction:", slopes[idx])
print("last coefficient correction:", delta_c)
print("uniform activation error bound / radius:", unit_error_bound)

def snake_coefficients(radius):
    radius = np.asarray(radius, dtype=np.float64)
    a = sgn[None,:]*base_a[None,:]/radius[:,None]
    c = radius[:,None]*unit_c[None,:]
    t = np.zeros_like(a)
    d = radius/4-c.sum(1)/2
    assert np.max(np.abs((a*c).sum(1)-.5)) < 1e-14
    return a,t,c,d

margin = 1.25
r1 = margin*s["probe_abs_pre1"]
first_error = unit_error_bound*r1
z2_error = (np.abs(s["source_w2"])*first_error[None,:,None,None]).sum((1,2,3))
r2 = margin*s["probe_abs_pre2"]+z2_error
a1,t1,c1,d1 = snake_coefficients(r1)
a2,t2,c2,d2 = snake_coefficients(r2)
fused = np.repeat(np.repeat(s["source_w2"], 2, axis=2), 2, axis=3)/4

# Global interval bounds for the actual analytic mixture, not empirical bounds.
h1lo = .5*bd["lo1"] + r1/4 - .5*np.abs(c1).sum(1)
h1hi = .5*bd["hi1"] + r1/4 + .5*np.abs(c1).sum(1)
h1lo = np.minimum(h1lo, 0)
h1hi = np.maximum(h1hi, 0)
wp = np.maximum(s["source_w2"],0)
wn = np.minimum(s["source_w2"],0)
z2hi = s["source_b2"] + (
    wp*h1hi[None,:,None,None]+wn*h1lo[None,:,None,None]).sum((1,2,3))
h2hi = .5*z2hi+r2/4+.5*np.abs(c2).sum(1)
anchor = np.ceil(np.maximum(h2hi,0)+1)
head = np.concatenate([s["source_head"],-s["source_head"]],axis=0)
bias = s["source_bias"]+(80/81)*(anchor@s["source_head"])

out = dict(w1=s["source_w1"].copy(), b1=s["source_b1"].copy(),
           w2=fused, b2=s["source_b2"].copy(),
           a1=a1,t1=t1,c1=c1,d1=d1,
           a2=a2,t2=t2,c2=c2,d2=d2,
           head=head,bias=bias,anchor=anchor)
out = {key: np.asarray(value,dtype=np.float64) for key,value in out.items()}
np.savez("/work/answer.npz", **out)
np.savez("/work/conversion_metadata.npz", r1=r1,r2=r2,
         error1=first_error,z2_error=z2_error,
         unit_error_bound=unit_error_bound,sgn=sgn)
print("r1:", r1)
print("r2:", r2)
print("first-layer approximation-induced z2 error bounds:", z2_error)
print("anchor:",anchor)
print("parameters:",sum(v.size for v in out.values()))

p = np.load("/work/pass_1.npz")
print("source logits from Pass 1:\n",p["source__outputs"])
for layer in ("pre1","pre2"):
    lo=p["source__preactivation_minimum_"+layer].min(0)
    hi=p["source__preactivation_maximum_"+layer].max(0)
    print(layer,"observed bounds:\n",np.c_[lo,hi])
