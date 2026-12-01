# WHY: Compute the minimum absolute non-zero pre-activation (p) for each unit from pass_4
import numpy as np

p4 = np.load('/work/pass_4.npz')
state = p4['source__state'][0]
inputs = np.load('/work/inputs_4096.npy')[0]
pub = np.load('/work/_public.npz')
W = pub['W']; U = pub['U']; b = pub['b']

T = 4096
h_prev = np.zeros(48)
p_values = []
for t in range(T):
    x = inputs[t]
    p = W @ h_prev + U @ x + b
    p_values.append(p)
    h_prev = state[t]
p_values = np.array(p_values)  # [T, 48]

min_abs_nonzero = np.full(48, np.inf)
for i in range(48):
    vals = p_values[:, i]
    nz = vals[vals != 0]
    if len(nz) > 0:
        min_abs_nonzero[i] = np.min(np.abs(nz))
    else:
        min_abs_nonzero[i] = 0

print("Min absolute non-zero p per unit:")
for i in range(48):
    print(f" unit {i:2d}: min|p| = {min_abs_nonzero[i]:.10f}")

print("\nOverall min|p| non-zero:", min_abs_nonzero.min())
# Find the unit with smallest
idx = np.argmin(min_abs_nonzero)
print(f"Smallest non-zero p: unit {idx}, value {min_abs_nonzero[idx]:.15f}")
