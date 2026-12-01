# WHY: Check the linear approximation quality for non-plastic units in A by simulating the linear system using actual x_t and plastic states from pass 1.
import numpy as np

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
A_out = data['A__outputs']  # (8,256,4)

# Load arrays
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

# We need the inputs that were used. We have them in /work/inputs8.npy
X = np.load('/work/inputs8.npy')  # (8,256,8)

def linear_nonplastic_sim(name, W_ih, W_hh, b_ih, b_hh, X, plastic_units, non_plastic_units):
    H = 64
    n_seq, T, _ = X.shape
    K = len(non_plastic_units)
    
    # Constant gates for non-plastic
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1 / (1 + np.exp(-(b_ir + b_hr)))
    z0 = 1 / (1 + np.exp(-(b_iz + b_hz)))
    r0_np = r0[non_plastic_units]
    z0_np = z0[non_plastic_units]
    
    # Weights
    W_in_all = W_ih[2*H:3*H]  # (H,8)
    W_hn_all = W_hh[2*H:3*H]  # (H,H)
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    # Build A_NN, A_NP, B_N, c_N
    W_hn_np_to_np = W_hn_all[non_plastic_units][:, non_plastic_units]  # (K,K)
    W_hn_np_to_p = W_hn_all[non_plastic_units][:, plastic_units]  # (K, P)
    W_in_np = W_in_all[non_plastic_units]  # (K,8)
    b_in_np = b_in_all[non_plastic_units]
    b_hn_np = b_hn_all[non_plastic_units]
    
    A_NN = np.diag(z0_np) + np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_np
    A_NP = np.diag((1 - z0_np) * r0_np) @ W_hn_np_to_p
    B_N = np.diag(1 - z0_np) @ W_in_np
    c_N = (1 - z0_np) * (b_in_np + r0_np * b_hn_np)
    
    # Simulate
    h_np_pred = np.zeros((n_seq, T, K))
    # We need the actual plastic states. We'll load from A_state.
    # For now, use the actual plastic states from data to drive the linear system.
    # But wait: the plastic states themselves depend on the non-plastic states. To check the linear approximation, we should use the actual plastic states from the true GRU.
    # That's fine.
    true_state = A_state  # we'll pass it
    for s in range(n_seq):
        h = np.zeros(K)
        for t in range(T):
            x_t = X[s, t]
            h_p = true_state[s, t, plastic_units]
            h = A_NN @ h + A_NP @ h_p + B_N @ x_t + c_N
            h_np_pred[s, t] = h
    return h_np_pred, A_NN, A_NP, B_N, c_N

# Get plastic/non-plastic for A
A_W_ih = arrays['A_W_ih']
W_ir = A_W_ih[:64]
W_iz = A_W_ih[64:128]
is_plastic_A = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
plastic_A = np.where(is_plastic_A)[0]
non_plastic_A = np.where(~is_plastic_A)[0]

print("Plastic A:", plastic_A)
print("Non-plastic A:", non_plastic_A)

h_np_pred_A, A_NN_A, A_NP_A, B_N_A, c_N_A = linear_nonplastic_sim(
    "A", arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'],
    X, plastic_A, non_plastic_A)

# Compare with actual non-plastic states
true_h_np_A = A_state[:, :, non_plastic_A]  # (8,256,48)

# Compute error
diff = true_h_np_A - h_np_pred_A
mse_per_unit = np.mean(diff**2, axis=(0,1))
print("MSE per non-plastic unit (first 10):", mse_per_unit[:10])
print("Max MSE:", np.max(mse_per_unit))
# Relative error per unit: std of actual
std_true = np.std(true_h_np_A, axis=(0,1))
print("Std per unit (first 10):", std_true[:10])
print("Ratio MSE/std^2 (first 10):", mse_per_unit[:10] / (std_true[:10]**2 + 1e-10))

# Overall normalized error for non-plastic states
total_mse = np.mean(diff**2)
total_var = np.var(true_h_np_A)
print(f"\nTotal normalized state error (RMSE/std): {np.sqrt(total_mse/total_var):.6f}")

# Also compute output error if we use predicted non-plastic states (keeping plastic states exact)
A_V = arrays['A_V']
A_c = arrays['A_c']
# Predicted full state = actual plastic + predicted non-plastic
full_state_pred = A_state.copy()
full_state_pred[:, :, non_plastic_A] = h_np_pred_A
y_pred = full_state_pred.reshape(-1, 64) @ A_V.T + A_c
y_true = A_out.reshape(-1, 4)
y_mean = np.mean(y_true, axis=0)
denom = np.mean(np.sum((y_true - y_mean)**2, axis=1))
mse_out = np.mean(np.sum((y_pred - y_true)**2, axis=1))
E_linear = np.sqrt(mse_out / denom)
print(f"Output E using linear non-plastic approx: {E_linear:.6f}")
