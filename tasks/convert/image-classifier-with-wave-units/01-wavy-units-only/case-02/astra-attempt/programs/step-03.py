# WHY: Write an analytic Fourier-to-Snake conversion, using no input/output fitting.
import numpy as np
S = np.load("/work/source_arrays.npz")
N = 15
k = 2*np.arange(N,dtype=np.float64)+1

def snake_relu(R):
    R = np.asarray(R,dtype=np.float64)
    q = np.pi*k[None,:]/(2*R[:,None])
    C = 4*R[:,None]/(np.pi**2*k[None,:]**2)
    a = np.zeros((len(R),16), dtype=np.float64)
    c = np.zeros_like(a)
    a[:,0], a[:,1], a[:,2:] = q[:,0], -q[:,0], q[:,1:]
    delta = (0.5 - np.sum(C[:,1:]*q[:,1:],axis=1))/q[:,0]
    c[:,0], c[:,1] = (C[:,0]+delta)/2, (C[:,0]-delta)/2
    c[:,2:] = C[:,1:]
    d = R/4 - C.sum(axis=1)/2
    assert np.max(np.abs(np.sum(a*c,axis=1)-0.5)) < 1e-14
    return a, np.zeros_like(a), c, d

domain1 = np.abs(S["source_b1"])+np.abs(S["source_w1"]).sum(axis=(1,2,3))
R1 = np.minimum(domain1,1.5*S["probe_abs_pre1"])
a1,t1,c1,d1 = snake_relu(R1)
# The omitted cosine-series tail is bounded by d1 on [-R1,R1].
propagated = np.abs(S["source_w2"]).sum(axis=(2,3)) @ d1
R2 = 1.5*S["probe_abs_pre2"] + propagated
a2,t2,c2,d2 = snake_relu(R2)
A = {k: np.array(S["source_"+k],dtype=np.float64)
     for k in ("w1","b1","w2","b2","head","bias")}
A.update(a1=a1,t1=t1,c1=c1,d1=d1,a2=a2,t2=t2,c2=c2,d2=d2)
np.savez("/work/answer.npz", **A)
np.savez("/work/analytic_design.npz", R1=R1,R2=R2,
         scalar_error1=d1,scalar_error2=d2,propagated=propagated)
print("R1:",R1)
print("R2:",R2)
print("Layer 1 scalar uniform error bounds:",d1)
print("Layer 2 scalar uniform error bounds:",d2)
print("Parameters:",sum(v.size for v in A.values()))
print("Saved /work/answer.npz")
