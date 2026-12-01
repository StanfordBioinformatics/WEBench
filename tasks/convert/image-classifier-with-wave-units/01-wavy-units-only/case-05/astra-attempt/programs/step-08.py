# WHY: Replace the rejected near-linear construction with an exact phase-pair identity.
# This is an algebraic parameterization change, not a response to network behavior.
import numpy as np
s = np.load("/work/supplied.npz")
cal = np.load("/work/conversion_analysis.npz")
odd = np.arange(1,30,2,dtype=np.float64)

def exact_snake_fourier(R):
    a = np.zeros((len(R),16),dtype=np.float64)
    t = np.zeros_like(a)
    c = np.zeros_like(a)
    a[:,:15] = np.pi*odd[None,:]/(2*R[:,None])
    c[:,:15] = 4*R[:,None]/(np.pi**2*odd[None,:]**2)
    residual = 0.5 - np.sum(a*c,axis=1)
    extra = residual/(2*a[:,0])
    a[:,15] = a[:,0]
    t[:,15] = np.pi/2
    c[:,0] += extra
    c[:,15] = extra
    d = R/4 - 0.5*np.sum(c,axis=1) - np.sum(c*t,axis=1)
    return a,t,c,d

out = {k: np.array(s["source_"+k],dtype=np.float64,copy=True)
       for k in ("w1","b1","w2","b2","head","bias")}
for layer in (1,2):
    for name,val in zip(("a","t","c","d"),exact_snake_fourier(cal[f"R{layer}"])):
        out[f"{name}{layer}"] = val
np.savez("/work/answer.npz",**out)
for k,v in out.items():
    print(k,v.shape,"max absolute coefficient:",float(np.max(np.abs(v))))
print("Linear coefficient identity error:",
      max(np.max(np.abs(np.sum(out[f"a{i}"]*out[f"c{i}"],axis=1)-0.5))
          for i in (1,2)))
