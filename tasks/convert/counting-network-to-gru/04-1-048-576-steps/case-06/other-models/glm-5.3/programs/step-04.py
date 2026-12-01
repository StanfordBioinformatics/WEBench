# WHY: Inspect raw entries (they should be exact dyadics) to determine the
# true per-column rescaling and the hand-built structure.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
n = 42
def f(x):
    return f"{x:+.6g}"
print("W nonzero entries per column:")
for j in range(n):
    entries = [(i, W[i,j]) for i in range(n) if W[i,j] != 0]
    s = " ".join(f"{i}:{f(w)}" for i,w in entries)
    print(f"col{j:3d}: {s}")
print("\nV nonzero per column:")
for j in range(n):
    entries = [(i, V[i,j]) for i in range(4) if V[i,j] != 0]
    print(f"col{j:3d}: " + " ".join(f"{i}:{f(v)}" for i,v in entries))
print("\nU rows:")
for i in range(n):
    print(f"{i:3d}: {f(U[i,0])} {f(U[i,1])} {f(U[i,2])}  b={f(b[i])}")
