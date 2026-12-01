# WHY: Compute the effect of dropping individual plastic units (setting state to 0) on the output error for A and B.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']
A_out = data['A__outputs']
B_state = data['B__state']
B_out = data['B__outputs']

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

def eval_drop_plastic(state, out, V, c, plastic_units):
    n_seq, T, H = state.shape
    state_flat = state.reshape(-1, H)
    out_flat = out.reshape(-1, 4)
    y_mean = np.mean(out_flat, axis=0)
    denom = np.mean(np.sum((out_flat - y_mean)**2, axis=1))
    
    # Baseline (all units)
    y_base = state_flat @ V.T + c
    # For each plastic unit, set to 0 and compute error
    errors = []
    for unit in plastic_units:
        state_mod = state_flat.copy()
        state_mod[:, unit] = 0.0
        y_mod = state_mod @ V.T + c
        mse = np.mean(np.sum((y_mod - y_base)**2, axis=1))
        rel_err = np.sqrt(mse / denom)
        errors.append((unit, rel_err))
    errors.sort(key=lambda x: x[1], reverse=True)
    return errors

# Plastic units for A
A_W_ih = arrays['A_W_ih']
W_ir = A_W_ih[:64]
W_iz = A_W_ih[64:128]
is_plastic_A = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
plastic_A = np.where(is_plastic_A)[0]
print("Plastic A:", plastic_A)

errors_A = eval_drop_plastic(A_state, A_out, arrays['A_V'], arrays['A_c'], plastic_A)
print("Error when setting plastic unit to 0 (A):")
for unit, err in errors_A:
    print(f"  unit {unit}: E={err:.6f}")

# Plastic B
B_W_ih = arrays['B_W_ih']
W_ir_B = B_W_ih[:64]
W_iz_B = B_W_ih[64:128]
is_plastic_B = np.any(W_ir_B != 0, axis=1) | np.any(W_iz_B != 0, axis=1)
plastic_B = np.where(is_plastic_B)[0]
print("\nPlastic B:", plastic_B)

errors_B = eval_drop_plastic(B_state, B_out, arrays['B_V'], arrays['B_c'], plastic_B)
print("Error when setting plastic unit to 0 (B):")
for unit, err in errors_B:
    print(f"  unit {unit}: E={err:.6f}")
