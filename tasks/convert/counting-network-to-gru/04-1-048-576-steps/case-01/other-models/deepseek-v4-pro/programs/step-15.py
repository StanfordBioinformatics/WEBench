# WHY: Print V columns, observed state ranges, and guess scaling factors
import numpy as np

data = np.load('/work/_public.npz')
V = data['V']
c = data['c']
b = data['b']

# Load state from pass_2
p2 = np.load('/work/pass_2.npz')
state = p2['source__state']  # [16, 256, 48]

print("Unit : V_col values (non-zero) | state min/max | state unique count | suggested d_i")
for i in range(48):
    v_col = V[:, i]
    nz = np.where(v_col != 0)[0]
    if len(nz) > 0:
        v_str = ", ".join([f"out{j}:{v_col[j]:g}" for j in nz])
    else:
        v_str = "all zero"
    s_vals = state[:, :, i]
    s_min = s_vals.min()
    s_max = s_vals.max()
    s_unique = np.unique(s_vals)
    unique_count = len(s_unique)
    # Guess d_i: we want to scale state to small integers. 
    # If state values are all multiples of some power of two, we can set d_i to make them integers.
    # We'll just print the non-zero state values for manual inspection
    if unique_count <= 10:
        s_vals_str = str(s_unique)
    else:
        s_vals_str = f"{unique_count} values"
    print(f"Unit {i:2d}: V=[{v_str}] | b={b[i]:g} | state min={s_min:g} max={s_max:g} | {s_vals_str}")
