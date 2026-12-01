# WHY: Find max negative p from pass_4
import numpy as np
p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
inputs = np.load('/work/inputs_4096.npy')[0]
pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']
T = 4096
p = np.zeros((T, 48))
h_prev = np.zeros(48)
for t in range(T):
    x = inputs[t]
    p[t] = W @ h_prev + U @ x + b
    h_prev = state[t]
min_p = p.min(axis=0)
print("Min p per unit:")
for i in range(48):
    if min_p[i] < 0:
        print(f" unit {i}: min p = {min_p[i]:.6f}")
