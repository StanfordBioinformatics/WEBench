# WHY: Implement a flexible reduction method with least-squares dynamics fitting, and test configurations.
import numpy as np
from sklearn.linear_model import Ridge  # not available? We can use numpy lstsq.

# Load data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (8,256,64)
B_state = data['B__state']
A_out = data['A__outputs']
B_out = data['B__outputs']
X = np.load('/work/inputs8.npy')  # (8,256,8)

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

def get_plastic_nonplastic(W_ih):
    H = 64
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    is_plastic = np.any(W_ir != 0, axis=1) | np.any(W_iz != 0, axis=1)
    return np.where(is_plastic)[0], np.where(~is_plastic)[0]

def compute_importance(state, V, W_ih, W_hh):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    V_P = V[:, plastic]  # (4, P)
    H_P = state[:, :, plastic].reshape(-1, len(plastic))
    var_P = np.var(H_P, axis=0)
    V_norm = np.linalg.norm(V_P, axis=0)
    direct_contrib = V_norm**2 * var_P
    
    # Outgoing influence on other plastic units
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PP = W_hr[plastic][:, plastic]
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    out_tot = np.sum(np.abs(W_hr_PP), axis=0) + np.sum(np.abs(W_hz_PP), axis=0) + np.sum(np.abs(W_hn_PP), axis=0)
    # remove self
    out_tot -= np.abs(np.diag(W_hr_PP)) + np.abs(np.diag(W_hz_PP)) + np.abs(np.diag(W_hn_PP))
    
    return plastic, direct_contrib, out_tot

plastic_A, contrib_A, out_A = compute_importance(A_state, arrays['A_V'], arrays['A_W_ih'], arrays['A_W_hh'])
plastic_B, contrib_B, out_B = compute_importance(B_state, arrays['B_V'], arrays['B_W_ih'], arrays['B_W_hh'])

# Sort by direct contribution
idx_A = np.argsort(contrib_A)
idx_B = np.argsort(contrib_B)

print("A plastic units sorted by contribution:")
for i in idx_A:
    print(f"  unit {plastic_A[i]}: contrib={contrib_A[i]:.6f}, out_tot={out_A[i]:.2f}")

print("\nB plastic units sorted by contribution:")
for i in idx_B:
    print(f"  unit {plastic_B[i]}: contrib={contrib_B[i]:.6f}, out_tot={out_B[i]:.2f}")

# Let's decide kept plastic: drop the smallest few.
# We'll keep top 14 for each (drop 2). The dropped will be indices: for A, the two smallest contrib.
drop_A = plastic_A[idx_A[:2]]  # smallest 2
keep_A = np.setdiff1d(plastic_A, drop_A)
drop_B = plastic_B[idx_B[:2]]
keep_B = np.setdiff1d(plastic_B, drop_B)

print("\nKept A plastic:", keep_A)
print("Kept B plastic:", keep_B)
