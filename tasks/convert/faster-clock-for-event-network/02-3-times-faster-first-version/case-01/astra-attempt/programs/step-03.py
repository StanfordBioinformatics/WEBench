# WHY: Verify an exact positive-diagonal coordinate change and remove units
# that cannot influence the outputs. This is weight algebra, not execution.
import numpy as np
ids = np.array([2,12,15,18,17,19,14,9,7,3,16,20,0,1,13])
names = ["C","Ctop","Czero","I","Itop","G","Gtop","Gzero",
         "P","K","Ktop","D","A","Atop","Q"]
s = np.array([2,1/16,1/16,32,1/16,1/4,8,1/16,
              1/8,1/32,4,16,1/32,2,16], dtype=np.float64)
omitted = np.setdiff1d(np.arange(21), ids)
assert not np.any(W["W"][np.ix_(ids, omitted)])
assert not np.any(W["V"][:, omitted])
M = s[:,None] * W["W"][np.ix_(ids,ids)] / s[None,:]
d = s * W["b"][ids]
R = W["V"][:,ids] / s[None,:]
initial = s * W["h0"][ids]
for i, name in enumerate(names):
    terms = [f"{M[i,j]:g}*{names[j]}" for j in range(len(ids)) if M[i,j]]
    print(f"{name}' = relu({' + '.join(terms)} + {d[i]:g}); initial={initial[i]:g}")
print("Readout coefficients:")
print(R)
print("Readout bias:", W["c"])
np.savez("/work/canonical_weights.npz", W=M, b=d, V=R, c=W["c"], h0=initial)
