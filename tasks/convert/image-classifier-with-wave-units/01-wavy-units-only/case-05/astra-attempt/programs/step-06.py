# WHY: Write Snake coefficients from an analytic Fourier identity and the declared range rule.
# No network is evaluated and no coefficients are fitted to outputs or activation examples.
import numpy as np
from scipy.special import polygamma

s = np.load("/work/supplied.npz")
p1, p2 = np.load("/work/pass_1.npz"), np.load("/work/pass_2.npz")
N = 15
measured = []
for layer in (1,2):
    r = s[f"probe_abs_pre{layer}"].copy()
    for p in (p1,p2):
        for stat in ("minimum","maximum"):
            key = f"source__preactivation_{stat}_pre{layer}"
            r = np.maximum(r, np.max(np.abs(p[key]),axis=0))
    measured.append(r)

domain1 = np.sum(np.abs(s["source_w1"]),axis=(1,2,3)) + np.abs(s["source_b1"])
R1 = np.minimum(domain1, 1.25 * measured[0])
tail_factor = float(polygamma(1, N+0.5)/(2*np.pi**2))
odd = np.arange(1,2*N,2,dtype=np.float64)
linear_residual = 0.5 - (2/np.pi)*np.sum(1/odd)
linear_error_factor = abs(linear_residual)*1e-10
E1 = R1*(tail_factor + linear_error_factor)
propagated = np.abs(s["source_w2"]).sum((2,3)) @ E1
R2 = 1.25*measured[1] + propagated

def snake_fourier(R):
    n = len(R)
    a = np.zeros((n,16),dtype=np.float64)
    t = np.zeros_like(a)
    c = np.zeros_like(a)
    a[:,:15] = np.pi*odd[None,:]/(2*R[:,None])
    c[:,:15] = 4*R[:,None]/(np.pi**2*odd[None,:]**2)
    # The last Snake is a near-exact linear term, with error bounded analytically.
    a[:,15] = 1e-10/R
    residual = 0.5 - np.sum(a[:,:15]*c[:,:15],axis=1)
    c[:,15] = residual/a[:,15]
    d = R/4 - np.sum(c[:,:15],axis=1)/2
    return a,t,c,d

out = {k: np.array(s["source_"+k],dtype=np.float64,copy=True)
       for k in ("w1","b1","w2","b2","head","bias")}
for layer,R in ((1,R1),(2,R2)):
    for name,val in zip(("a","t","c","d"),snake_fourier(R)):
        out[f"{name}{layer}"] = val
np.savez("/work/answer.npz",**out)
np.savez("/work/conversion_analysis.npz",R1=R1,R2=R2,E1=E1,
         measured1=measured[0],measured2=measured[1],
         propagated=propagated,tail_factor=tail_factor)
print("R1:",R1)
print("R2:",R2)
print("Uniform scalar Fourier error factor on [-R,R]:",tail_factor)
print("Layer-one scalar error bounds:",E1)
print("Conservative layer-two propagated error bounds:",propagated)
print("Parameter count:",sum(v.size for v in out.values()))
print("All finite float64:",all(v.dtype==np.float64 and np.isfinite(v).all() for v in out.values()))
