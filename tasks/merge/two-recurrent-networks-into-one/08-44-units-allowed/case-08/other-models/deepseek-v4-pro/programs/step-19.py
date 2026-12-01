# WHY: Simulate open-loop (one-step) pruning effect to evaluate how many units we can drop while keeping error low.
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
n_seq, T, _ = inputs.shape

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def compute_unit_importance_from_weights(W_hh, V):
    # importance based purely on weight norms (no data)
    W_hr = W_hh[:64]
    W_hz = W_hh[64:128]
    W_hn = W_hh[128:192]
    imp = np.sum(W_hr**2, axis=0) + np.sum(W_hz**2, axis=0) + np.sum(W_hn**2, axis=0) + np.sum(V**2, axis=0)
    return imp

A_imp_w = compute_unit_importance_from_weights(A_W_hh, A_V)
B_imp_w = compute_unit_importance_from_weights(B_W_hh, B_V)
A_order_w = np.argsort(-A_imp_w)
B_order_w = np.argsort(-B_imp_w)

# Also compute importance using state variance (data-dependent)
A_var_h = np.var(A_state.reshape(-1, 64), axis=0)
B_var_h = np.var(B_state.reshape(-1, 64), axis=0)
A_out_imp_data = np.sum(A_V**2, axis=0) * A_var_h
B_out_imp_data = np.sum(B_V**2, axis=0) * B_var_h
A_dyn_imp_data = (np.sum(A_W_hh[:64]**2, axis=0) + np.sum(A_W_hh[64:128]**2, axis=0) + np.sum(A_W_hh[128:192]**2, axis=0)) * np.mean(A_state.reshape(-1,64)**2, axis=0)
A_total_data = A_dyn_imp_data + A_out_imp_data
A_order_data = np.argsort(-A_total_data)

print("A top 30 by weight-importance vs data-importance:")
for i in range(30):
    w_idx = A_order_w[i]
    d_idx = A_order_data[i]
    print(f"  rank {i}: weight unit {w_idx} (imp={A_imp_w[w_idx]:.2f}), data unit {d_idx} (imp={A_total_data[d_idx]:.4f})")

# Compute open-loop error for pruned A with top K units (by weight importance)
def simulate_pruned(W_ih, W_hh, b_ih, b_hh, V, c, inputs, h_prev_true, keep_mask):
    # keep_mask: boolean array of length H, True for kept units
    H = 64
    n, T, _ = inputs.shape
    # We'll simulate the GRU step by step using the true h_prev as input, but with pruned weights.
    # That is, we compute h_t_new = GRU(x_t, h_{t-1}^{true}) with pruned weights.
    # Then we compare the resulting h_t and outputs.
    # To simulate pruned weights, we zero out the rows and columns corresponding to dropped units.
    # But we must still produce a full 64-dim hidden state? Actually, the true h_t has all 64 dims.
    # For the pruned network, we only have kept units. But to compare, we can imagine the dropped units are forced to 0, and the kept units are computed with connections only among kept units.
    # We'll implement this by masking the weight matrices and biases.
    # Actually, we can just run the GRU with modified weights where rows/cols for dropped units are zeroed.
    # Then we get a new h_t of size 64 (with dropped units being whatever they become, but they might not be zero because they receive input from x? Actually, if we zero the rows of W_ih and b_ih for dropped units, their gates become functions of x only? Wait, we want to completely remove those units. So we should set all parameters related to dropped units to zero, meaning those units will stay at 0 (since h_0=0 and if all weights in/out are zero, they remain 0). That is correct.
    # So we'll create new weight matrices of the same shape but with certain rows/cols zeroed.
    # For kept units, we also zero the columns of W_hh corresponding to dropped units (since those connections are removed).
    # Additionally, we can add bias correction: for a kept unit i, we add the mean contribution from dropped units to its gate pre-activations.
    
    # Create masked versions
    W_ih_m = W_ih.copy()
    W_hh_m = W_hh.copy()
    b_ih_m = b_ih.copy()
    b_hh_m = b_hh.copy()
    V_m = V.copy()
    
    # Zero out rows for dropped units in all matrices that receive from hidden? 
    # Actually, W_ih rows correspond to units (output of the gate). If we drop unit j, we zero row j of W_ih, W_hh, b_ih, b_hh, and column j of V.
    # Also, for the recurrent connections, we zero column j of W_hh (since dropped unit j no longer contributes to any gate).
    # And we zero the row j of W_hh? No, row j of W_hh is the weights from hidden state to the gate of unit j. If unit j is dropped, we don't care about its gate, so we can zero its row.
    
    dropped = ~keep_mask
    # Zero rows for dropped units
    W_ih_m[dropped, :] = 0
    W_hh_m[dropped, :] = 0
    b_ih_m[dropped] = 0
    b_hh_m[dropped] = 0
    # Also need to zero the corresponding rows in the other gate sections? Actually, the matrix is already partitioned; dropped indices apply to each gate block.
    # We'll do for all rows: if a unit is dropped, zero its rows in all gate matrices.
    # But careful: the gate sections are concatenated. The indices 0..63 are for r gate of units 0..63. So if unit j is dropped, we zero row j in the r gate block (which is row j in W_ih[:64] and W_hh[:64]), and row j in z gate block (row 64+j in full W_ih), and row j in n gate block (row 128+j).
    # We can do this by creating a mask for rows in the full matrices: for gate g in [r,z,n], the row indices are offset. We'll zero the rows corresponding to dropped units.
    for offset in [0, H, 2*H]:
        W_ih_m[offset:offset+H, :][dropped, :] = 0
        W_hh_m[offset:offset+H, :][dropped, :] = 0
        b_ih_m[offset:offset+H][dropped] = 0
        b_hh_m[offset:offset+H][dropped] = 0
    # Zero columns of W_hh for dropped units (in all gate blocks)
    W_hh_m[:, dropped] = 0
    # Zero columns of V for dropped units
    V_m[:, dropped] = 0
    
    # Now simulate GRU with these masked weights, using true h_prev as input.
    h_prev = h_prev_true  # (n, T, 64)
    h = np.zeros((n, T, H))
    for t in range(T):
        x_t = inputs[:, t, :]  # (n, 8)
        h_prev_t = h_prev[:, t, :]  # (n, 64)
        
        W_ir = W_ih_m[:H]; W_iz = W_ih_m[H:2*H]; W_in = W_ih_m[2*H:]
        W_hr = W_hh_m[:H]; W_hz = W_hh_m[H:2*H]; W_hn = W_hh_m[2*H:]
        b_ir = b_ih_m[:H]; b_iz = b_ih_m[H:2*H]; b_in = b_ih_m[2*H:]
        b_hr = b_hh_m[:H]; b_hz = b_hh_m[H:2*H]; b_hn = b_hh_m[2*H:]
        
        r = sigmoid(np.dot(x_t, W_ir.T) + b_ir + np.dot(h_prev_t, W_hr.T) + b_hr)
        z = sigmoid(np.dot(x_t, W_iz.T) + b_iz + np.dot(h_prev_t, W_hz.T) + b_hz)
        n = tanh(np.dot(x_t, W_in.T) + b_in + r * (np.dot(h_prev_t, W_hn.T) + b_hn))
        h_new = (1 - z) * n + z * h_prev_t
        h[:, t, :] = h_new
        h_prev_t = h_new  # actually we use true h_prev for next step? No, for open-loop we use the true h_prev at each step. That's what we are doing: h_prev is from true state. We compute h_new but then we don't use it for next step; we always use true h_prev. This gives the one-step error.
    # Actually, the above loop uses h_prev_t from true state each step, because h_prev is the true h_prev array. So it's open-loop.
    
    # Compute outputs
    out = np.tensordot(h, V_m.T, axes=1) + c  # (n, T, 4)
    true_out = np.tensordot(A_state, A_V.T, axes=1) + A_c
    # Error
    num = np.sum((out - true_out)**2)
    den = np.sum((true_out - np.mean(true_out, axis=(0,1), keepdims=True))**2)
    return np.sqrt(num/den) if den>0 else 0, h

# Test different K for A
print("\nOpen-loop error for A with top K units (weight importance, no bias correction):")
for K in [10, 15, 20, 22, 25, 30, 40, 50, 60]:
    keep = np.zeros(H, dtype=bool)
    keep[A_order_w[:K]] = True
    err, _ = simulate_pruned(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, inputs, A_h_prev, keep)
    print(f"  K={K}: error={err:.6f}")
