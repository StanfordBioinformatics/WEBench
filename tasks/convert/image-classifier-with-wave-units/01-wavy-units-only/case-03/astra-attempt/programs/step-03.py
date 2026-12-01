# WHY: Construct the target from an analytic 16-term Fourier expansion of ReLU, with no behavioral fitting.
import numpy as np
S = np.load("/work/source_arrays.npz")
D = np.load("/work/analytic_design.npz")
m = np.arange(1,32,2,dtype=np.float64)
sgn = D["signs"]

def snake_fourier(R):
    R = np.asarray(R, dtype=np.float64)
    a = sgn[None,:]*np.pi*m[None,:]/(2*R[:,None])
    c = 4*R[:,None]/(np.pi**2*m[None,:]**2)
    residual = .5 - np.sum(c*a, axis=1)
    correction = residual/a[:,-1]
    c[:,-1] += correction
    t = np.zeros_like(a)
    d = R/4 - .5*np.sum(c,axis=1)
    # Fourier-tail triangle bound, including the tiny algebraic slope correction.
    err = R*(.25 - 2/np.pi**2*np.sum(1/m**2)) + .5*np.abs(correction)
    return a,t,c,d,err

R1 = np.minimum(1.5*S["probe_abs_pre1"], D["B1"])
a1,t1,c1,d1,e1 = snake_fourier(R1)
propagated = (np.abs(S["source_w2"])*e1[None,:,None,None]).sum(axis=(1,2,3))
R2 = 1.5*S["probe_abs_pre2"] + propagated
a2,t2,c2,d2,e2 = snake_fourier(R2)
out = {
    "w1": S["source_w1"], "b1": S["source_b1"],
    "w2": S["source_w2"], "b2": S["source_b2"],
    "a1": a1, "t1": t1, "c1": c1, "d1": d1,
    "a2": a2, "t2": t2, "c2": c2, "d2": d2,
    "head": S["source_head"], "bias": S["source_bias"]
}
out = {k:np.asarray(v,dtype=np.float64) for k,v in out.items()}
np.savez("/work/answer.npz", **out)
np.savez("/work/range_design.npz", R1=R1,R2=R2,e1=e1,e2=e2,propagated=propagated)
print("first-layer approximation intervals +/-", R1)
print("second-layer approximation intervals +/-", R2)
print("first-layer uniform error bounds", e1)
print("second-layer uniform error bounds", e2)
print("propagated first-layer worst-case errors", propagated)
print("linear coefficient max error",
      np.max(np.abs(np.sum(a1*c1,axis=1)-.5)),
      np.max(np.abs(np.sum(a2*c2,axis=1)-.5)))
print("parameters", sum(v.size for v in out.values()))
print("saved /work/answer.npz")
