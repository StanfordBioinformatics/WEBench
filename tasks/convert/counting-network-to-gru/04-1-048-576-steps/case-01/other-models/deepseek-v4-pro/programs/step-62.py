# WHY: Compute max |U_i x + b_i| for each unit over the input domain
import numpy as np

pub = np.load('/work/_public.npz')
U = pub['U']
b = pub['b']

max_abs = np.zeros(48)
for i in range(48):
    vals = []
    for x0 in [-1, 1]:
        for x1 in [-1, 1]:
            for x2 in [-1, 1]:
                val = U[i,0]*x0 + U[i,1]*x1 + U[i,2]*x2 + b[i]
                vals.append(val)
    max_abs[i] = max(abs(v) for v in vals)
print("Max |Ux+b| per unit:")
for i in range(48):
    print(f" unit {i:2d}: {max_abs[i]:.6f}")
print("Global max:", max_abs.max())
