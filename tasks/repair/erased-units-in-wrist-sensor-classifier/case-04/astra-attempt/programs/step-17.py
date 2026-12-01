# WHY: Check locally installed numerical/symbolic tools and inspect exact initialization-trace consistency.
import importlib.util, numpy as np
for name in ["z3","numba","torch","jax","sklearn","ortools","pyscipopt"]:
    spec=importlib.util.find_spec(name)
    print(name, bool(spec))
w=np.load("/work/source_weights.npz")
C,D,c=w["W3"],w["W4"],w["b3"]
rows=[124,255,318]
print("untouched-row biases",c[rows],"grid",c[rows]*2**25)
print("outgoing values on default uniform lattice")
bound=float(np.float32(1/np.sqrt(320)))
for j in rows:
    vals=D[:,j]
    u=(vals+bound)/(2*bound)*2**24
    r=np.rint(u)
    rec=(r*(2*bound)/2**24-bound).astype(np.float32).astype(float)
    print(j,"fraction exact FMA-grid",np.mean(rec==vals),"max abs",np.max(abs(vals)))
