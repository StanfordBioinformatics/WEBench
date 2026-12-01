# WHY: Structural + interval analysis of the source weights only (no network run):
# (1) iterate sound upper bounds H_i on each unit's value over ALL admissible input sequences
#     (h_i = relu(...) <= relu(b_i + |U_i| + sum_j max(W,0) H_j)); units with H_i = 0 are provably dead.
# (2) backward reachability from the read-out V to find relevant units.
# (3) dump the live subgraph (in/out edges) for semantic reverse-engineering.
import numpy as np
W, U, b, V, c = (np.load('/work/_public.npz')[k] for k in ['W','U','b','V','c'])
n = 48
Wp = np.maximum(W, 0.0)
absU = np.abs(U).sum(1)
H = np.zeros(n)
for it in range(20000):
    Hn = np.maximum(b + absU + Wp @ H, 0.0)
    if np.allclose(Hn, H, rtol=0, atol=1e-12):
        H = Hn; break
    H = np.maximum(H, Hn)
print("converged fixpoint bounds (2-norm growth check):")
print("H =", np.array2string(H, precision=4, suppress_small=True, max_line_width=200))
live = H > 1e-9
print("dead units:", [i for i in range(n) if not live[i]])
# forward reachability from live input units
inp = np.nonzero(absU > 0)[0]
fwd = np.zeros(n, bool); fwd[inp] = True
for _ in range(n):
    fwd = fwd | (fwd @ Wp > 0)
print("input-driven units:", inp.tolist())
print("not driven by inputs:", [i for i in range(n) if not fwd[i]])
# backward from outputs
out = np.unique(np.nonzero(V)[1])
bwd = np.zeros(n, bool); bwd[out] = True
Wnz = (W != 0)
for _ in range(n):
    bwd = bwd | (Wnz @ bwd > 0) | (bwd & False)
    # careful: unit i influences outputs if it reads a unit that does
    bwd_new = bwd | (Wnz.any(1) & False)
bwd = np.zeros(n, bool)
bwd[out] = True
for _ in range(n + 1):
    bwd = bwd | (Wnz[:, bwd].any(1))
print("units read by outputs:", out.tolist())
print("irrelevant (cannot reach outputs):", [i for i in range(n) if not bwd[i]])
print("live AND relevant:", [i for i in range(n) if bwd[i] and fwd[i] and live[i]])
print()
print("=== per-unit details (live&relevant only) ===")
for i in range(n):
    if not (bwd[i] and fwd[i] and live[i]): continue
    nz = np.nonzero(W[i])[0]
    ins = " ".join(f"{j}:{W[i,j]:.6g}" for j in nz)
    outsz = " ".join(f"{j}:{W[j,i]:.6g}" for j in np.nonzero(W[:,i])[0])
    print(f"u{i}: U={U[i]} b={b[i]:.6g} bound={H[i]:.4g}")
    print(f"   in : {ins}")
    print(f"   out: {outsz}  Vcol={V[:,i]}")
