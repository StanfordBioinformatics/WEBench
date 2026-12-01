# WHY: For A, compute the increase in squared error when each non-plastic unit is replaced by its mean, to rank their importance.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
A_out = data['A__outputs']  # (8,256,4)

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

A_V = arrays['A_V']
A_c = arrays['A_c']

# Identify plastic/non-plastic
A_W_ih = arrays['A_W_ih']
W_ir = A_W_ih[:64]
W_iz = A_W_ih[64:128]
is_plastic_A = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
plastic_A = np.where(is_plastic_A)[0]
non_plastic_A = np.where(~is_plastic_A)[0]

A_state_flat = A_state.reshape(-1, 64)
A_out_flat = A_out.reshape(-1, 4)

# Compute mean of each non-plastic unit
mean_h = np.mean(A_state_flat, axis=0)  # (64,)
# Baseline output
y_orig = A_out_flat
y_mean = np.mean(y_orig, axis=0)
denom = np.mean(np.sum((y_orig - y_mean)**2, axis=1))

# For each non-plastic unit, compute error when replaced by its mean
errors = []
for unit in non_plastic_A:
    state_mod = A_state_flat.copy()
    state_mod[:, unit] = mean_h[unit]
    y_mod = state_mod @ A_V.T + A_c
    mse = np.mean(np.sum((y_mod - y_orig)**2, axis=1))
    rel_err = np.sqrt(mse / denom)
    errors.append((unit, rel_err))

# Sort by error
errors.sort(key=lambda x: x[1], reverse=True)
print("A: Error when replacing non-plastic unit with its mean:")
for unit, err in errors[:20]:
    print(f"  unit {unit}: E={err:.6f}")
print("...")
for unit, err in errors[-10:]:
    print(f"  unit {unit}: E={err:.6f}")

# Baseline error with all non-plastic kept (should be 0)
# Now compute error when keeping top K non-plastic and replacing rest with mean
for K in [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]:
    if K == 0:
        keep_units = []
    elif K >= len(non_plastic_A):
        keep_units = non_plastic_A
    else:
        keep_units = [u for u, _ in errors[:K]]
    replace_units = [u for u in non_plastic_A if u not in keep_units]
    state_mod = A_state_flat.copy()
    for u in replace_units:
        state_mod[:, u] = mean_h[u]
    y_mod = state_mod @ A_V.T + A_c
    mse = np.mean(np.sum((y_mod - y_orig)**2, axis=1))
    rel_err = np.sqrt(mse / denom)
    print(f"K={K}: E={rel_err:.6f} (keeping {len(keep_units)} non-plastic, replacing {len(replace_units)})")
