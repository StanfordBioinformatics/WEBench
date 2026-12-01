# WHY: Load A state from pass 1, compute mean of non-plastic units, evaluate error when replacing non-plastic units with their mean.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8, 256, 64)
A_out = data['A__outputs']  # (8, 256, 4)

# Load arrays for A
arrays = {}
for prefix in ['A_', 'B_']:
    for suffix in ['W_ih', 'W_hh', 'b_ih', 'b_hh', 'V', 'c']:
        name = prefix + suffix
        try:
            arr = eval(name)
            arrays[name] = arr
        except NameError:
            pass
if not arrays:
    from __main__ import W
    for k, v in W.items():
        arrays[k] = v

A_W_ih = arrays['A_W_ih']
A_W_hh = arrays['A_W_hh']
A_b_ih = arrays['A_b_ih']
A_b_hh = arrays['A_b_hh']
A_V = arrays['A_V']
A_c = arrays['A_c']

# Identify plastic units
W_ir = A_W_ih[:64]
W_iz = A_W_ih[64:128]
is_plastic_A = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
plastic_A = np.where(is_plastic_A)[0]
non_plastic_A = np.where(~is_plastic_A)[0]
print("Plastic A:", plastic_A)
print("Non-plastic A:", non_plastic_A)

# Compute mean state of non-plastic units over the 8 sequences
A_state_flat = A_state.reshape(-1, 64)
mean_h_non_plastic = np.mean(A_state_flat[:, non_plastic_A], axis=0)  # (48,)
print("Mean of non-plastic states:", mean_h_non_plastic[:10], "...")

# Also compute mean of plastic units? They vary, but we can use their actual states for now.
# To evaluate error of constant approximation, we reconstruct output with non-plastic states replaced by their means.
A_state_approx = A_state_flat.copy()
A_state_approx[:, non_plastic_A] = mean_h_non_plastic  # constant over time
y_approx = A_state_approx @ A_V.T + A_c
y_orig = A_out.reshape(-1, 4)

# Compute relative error E (as defined)
mse = np.mean(np.sum((y_approx - y_orig)**2, axis=1))
y_mean = np.mean(y_orig, axis=0)
denom = np.mean(np.sum((y_orig - y_mean)**2, axis=1))
E = np.sqrt(mse / denom)
print(f"\nError E (non-plastic replaced by mean): {E:.6f}")

# Also compute the error for the last quarter (steps 193-256)
T = 256
last_quarter = slice(192, 256)
A_state_last = A_state[:, last_quarter, :].reshape(-1, 64)
A_out_last = A_out[:, last_quarter, :].reshape(-1, 4)
A_state_last_approx = A_state_last.copy()
A_state_last_approx[:, non_plastic_A] = mean_h_non_plastic  # using same mean
y_approx_last = A_state_last_approx @ A_V.T + A_c
y_orig_last = A_out_last
mse_last = np.mean(np.sum((y_approx_last - y_orig_last)**2, axis=1))
y_mean_last = np.mean(y_orig_last, axis=0)
denom_last = np.mean(np.sum((y_orig_last - y_mean_last)**2, axis=1))
F = np.sqrt(mse_last / denom_last)
print(f"Error F (last quarter): {F:.6f}")

# Now, what if we also set the non-plastic units to zero? Let's check that error.
A_state_zero = A_state_flat.copy()
A_state_zero[:, non_plastic_A] = 0.0
y_zero = A_state_zero @ A_V.T + A_c
mse_zero = np.mean(np.sum((y_zero - y_orig)**2, axis=1))
E_zero = np.sqrt(mse_zero / denom)
print(f"Error E (non-plastic set to 0): {E_zero:.6f}")
