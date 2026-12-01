# WHY: Compute importance scores using recorded states, and determine bias corrections for pruned subsets.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
inputs = np.load('/work/inputs.npy')
A_state = pass1['A__state']  # (8, 256, 64)
B_state = pass1['B__state']

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']
A_W_hh = src['A_W_hh']
A_b_ih = src['A_b_ih']
A_b_hh = src['A_b_hh']
A_V = src['A_V']
A_c = src['A_c']
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

H = 64
n, T, _ = inputs.shape

# Prepare h_prev (shifted state)
A_h_prev = np.concatenate([np.zeros((n, 1, H)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n, 1, H)), B_state[:, :-1, :]], axis=1)

# Compute second moment E[h^2] and variance for each unit
A_h_flat = A_state.reshape(-1, H)
B_h_flat = B_state.reshape(-1, H)
A_second_moment = np.mean(A_h_flat**2, axis=0)
B_second_moment = np.mean(B_h_flat**2, axis=0)
A_var = np.var(A_h_flat, axis=0)
B_var = np.var(B_h_flat, axis=0)
A_mean = np.mean(A_h_flat, axis=0)
B_mean = np.mean(B_h_flat, axis=0)

# Also for h_prev (which is almost same as state, except first step is zero)
A_hp_flat = A_h_prev.reshape(-1, H)
B_hp_flat = B_h_prev.reshape(-1, H)
A_hp_mean = np.mean(A_hp_flat, axis=0)
B_hp_mean = np.mean(B_hp_flat, axis=0)

# Compute importance for each unit (using h_prev second moment for gate influence, and state variance for output influence)
def compute_importance(W_hh, V, second_moment, var):
    H = W_hh.shape[1]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    imp = np.zeros(H)
    for j in range(H):
        gate_inf = (np.sum(W_hr[:,j]**2) + np.sum(W_hz[:,j]**2) + np.sum(W_hn[:,j]**2)) * second_moment[j]
        out_inf = np.sum(V[:,j]**2) * var[j]
        imp[j] = gate_inf + out_inf
    return imp

A_imp = compute_importance(A_W_hh, A_V, A_second_moment, A_var)
B_imp = compute_importance(B_W_hh, B_V, B_second_moment, B_var)

A_order = np.argsort(-A_imp)
B_order = np.argsort(-B_imp)

print("A importance (top 30):")
for i in range(30):
    idx = A_order[i]
    print(f"  {idx}: imp={A_imp[idx]:.6f}, mean={A_mean[idx]:.6f}, var={A_var[idx]:.6f}, 2nd_mom={A_second_moment[idx]:.6f}")

print("\nB importance (top 30):")
for i in range(30):
    idx = B_order[i]
    print(f"  {idx}: imp={B_imp[idx]:.6f}, mean={B_mean[idx]:.6f}, var={B_var[idx]:.6f}, 2nd_mom={B_second_moment[idx]:.6f}")

# Cumulative importance
total_A = np.sum(A_imp)
total_B = np.sum(B_imp)
print("\nCumulative A importance:")
for k in [5, 10, 15, 20, 22, 25, 30]:
    print(f"  Top {k}: {np.sum(A_imp[A_order[:k]])/total_A*100:.2f}%")
print("Cumulative B importance:")
for k in [5, 10, 15, 20, 22, 25, 30]:
    print(f"  Top {k}: {np.sum(B_imp[B_order[:k]])/total_B*100:.2f}%")
