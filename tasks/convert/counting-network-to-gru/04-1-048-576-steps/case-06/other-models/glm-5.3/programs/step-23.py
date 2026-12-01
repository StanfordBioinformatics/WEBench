# WHY: Decode each unit's recurrence from the verified weights: identify FSM bits,
# counters, delay line, registers, and the output head. Pure weight analysis.
import numpy as np
d = np.load('/work/_public.npz')
W,U,b,V,c = d['W'],d['U'],d['b'],d['V'],d['c']
n = 42
for i in range(n):
    ins = [(j, W[i,j]) for j in range(n) if W[i,j]!=0]
    u = [U[i,q] for q in range(3)]
    print(f"u{i:2d} <- relu(" + ", ".join(f"{w:g}*h{j}" for j,w in ins) +
          (f", {u[0]:g}*x0" if u[0] else "") + (f", {u[1]:g}*x1" if u[1] else "") +
          (f", {u[2]:g}*x2" if u[2] else "") + f", bias {b[i]:g})")
print()
for o in range(4):
    print(f"y{o} = {c[o]:g} + " + " + ".join(f"{V[o,j]:g}*h{j}" for j in range(n) if V[o,j]!=0))
