# WHY: For each source unit, analyze Ux+b when pre-activation p <= 0, using pass_4 data
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
inputs = np.load('/work/inputs_4096.npy')[0]
pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']

T = 4096
p = np.zeros((T, 48))
h_prev = np.zeros(48)
Ux_plus_b = np.zeros((T, 48))
for t in range(T):
    x = inputs[t]
    Ux_plus_b[t] = U @ x + b
    p[t] = W @ h_prev + Ux_plus_b[t]
    h_prev = state[t]

for i in range(48):
    neg_mask = p[:, i] <= 0
    if np.any(neg_mask):
        Ux_neg = Ux_plus_b[neg_mask, i]
        if np.allclose(Ux_neg, 0):
            print(f"Unit {i}: Ux+b = 0 when p<=0")
        else:
            # check if Ux+b is always <= 0 or always >=0?
            print(f"Unit {i}: when p<=0, Ux+b min={Ux_neg.min():.4f}, max={Ux_neg.max():.4f}")
    else:
        print(f"Unit {i}: p always >0")
