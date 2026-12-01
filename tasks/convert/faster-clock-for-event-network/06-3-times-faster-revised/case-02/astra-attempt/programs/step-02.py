# WHY: Apply an exact diagonal coordinate change to the weights, not a network execution.
import numpy as np
s = np.array([.5,4,32,8,8,8,1/32,1/4,1/16,8,2,32,1/8,1/4,1,1/16,4,1/16,1.], dtype=np.float64)
names = ["event3","clock10","unused_clock7","event2","wrap10","event1",
         "clock11","wrap7","carry5","count5","unused_carry7","carry7",
         "count7","wrap11","clock7","event4","carry11","unused_wrap7","carry10"]
A = np.asarray(W["W"]) * s[None,:] / s[:,None]
d = np.asarray(W["b"]) / s
C = np.asarray(W["V"]) * s[None,:]
z0 = np.asarray(W["h0"]) / s
for i, name in enumerate(names):
    terms = [(names[j], float(A[i,j])) for j in np.flatnonzero(A[i])]
    print(name, "incoming =", terms, "bias =", d[i], "initial coordinate =", z0[i])
print("normalized readout:", C)
print("output offset:", W["c"])
np.savez("/work/source_copy.npz", **{k:np.array(W[k]) for k in ["W","b","V","c","h0"]})
np.save("/work/source_start.npy", np.asarray(W["h0"])[None,:])
np.savez("/work/normalized.npz", W=A, b=d, V=C, c=W["c"], h0=z0, scales=s)
