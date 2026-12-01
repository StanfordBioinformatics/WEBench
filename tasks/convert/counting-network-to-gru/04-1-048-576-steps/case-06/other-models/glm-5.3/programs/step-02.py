# WHY: Load source arrays from _public.npz and undo the power-of-two unit
# rescaling (h'_j = 2^k h_j), to reveal the hand-built half-integer weights.
import numpy as np
d = np.load('/work/_public.npz')
print("keys:", list(d.keys()))
W,U,b,V,c = d['W'],d['U'),None,None,None
