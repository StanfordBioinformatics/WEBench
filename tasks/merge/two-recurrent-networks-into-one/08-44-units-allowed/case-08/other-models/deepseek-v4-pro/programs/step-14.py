# WHY: Compute importance scores and determine which units to keep for A and B
import numpy as np

# Load data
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
n_seq, T, _ = inputs.shape

# Prepare previous hidden states (h_{t-1})
# state[t] is h_t, so h_prev[t] = 0 for t=0, else state[t-1]
A_h_prev = np.concatenate([np.zeros((n_seq, 1, H)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n_seq, 1, H)), B_state[:, :-1, :]], axis=1)

# For each unit j, compute its dynamic importance as sum over gates of ||W_g[:,j]||^2 * mean(h_j^2)
# Also output importance: ||V[:,j]||^2 * var(h_j)
# We'll use h_prev for consistency with gate influence (though state h_t is similar)
def compute_importance(W_hh, V, h_prev):
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    importance = np.zeros(H)
    for j in range(H):
        ms_h = np.mean(h_prev[:,:,j]**2)
        var_h = np.var(h_prev[:,:,j])
        dynamic = (np.sum(W_hr[:,j]**2) + np.sum(W_hz[:,j]**2) + np.sum(W_hn[:,j]**2)) * ms_h
        output = np.sum(V[:,j]**2) * var_h
        importance[j] = dynamic + output
    return importance, dynamic, output

A_imp, A_dyn, A_out = compute_importance(A_W_hh, A_V, A_h_prev)
B_imp, B_dyn, B_out = compute_importance(B_W_hh, B_V, B_h_prev)

# Sort units by importance descending
A_order = np.argsort(-A_imp)
B_order = np.argsort(-B_imp)

# Print top 30 with details
print("A top 30:")
for i in range(30):
    idx = A_order[i]
    print(f"  unit {idx}: imp={A_imp[idx]:.6f}, dyn={A_dyn[idx]:.6f}, out={A_out[idx]:.6f}, mean_abs_h={np.mean(np.abs(A_h_prev[:,:,idx])):.6f}")

print("\nB top 30:")
for i in range(30):
    idx = B_order[i]
    print(f"  unit {idx}: imp={B_imp[idx]:.6f}, dyn={B_dyn[idx]:.6f}, out={B_out[idx]:.6f}, mean_abs_h={np.mean(np.abs(B_h_prev[:,:,idx])):.6f}")

# Compute cumulative importance
total_A = np.sum(A_imp)
total_B = np.sum(B_imp)
print(f"\nTotal A importance: {total_A:.6f}")
print(f"Total B importance: {total_B:.6f}")
for k in [10, 15, 20, 22, 25, 30]:
    cum_A = np.sum(A_imp[A_order[:k]]) / total_A
    cum_B = np.sum(B_imp[B_order[:k]]) / total_B
    print(f"Top {k}: A cum={cum_A:.4f}, B cum={cum_B:.4f}")

# Based on this, we can decide how many units to allocate to each.
# We need total 44. Let's see what proportion of importance we can capture.
