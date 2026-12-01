# WHY: Build candidate merged GRU with 22 units for A and 22 for B, using importance scores from recorded states, and save to answer.npz
import numpy as np

# Load source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']  # (192,8)
A_W_hh = src['A_W_hh']  # (192,64)
A_b_ih = src['A_b_ih']  # (192,)
A_b_hh = src['A_b_hh']  # (192,)
A_V = src['A_V']        # (4,64)
A_c = src['A_c']        # (4,)
B_W_ih = src['B_W_ih']
B_W_hh = src['B_W_hh']
B_b_ih = src['B_b_ih']
B_b_hh = src['B_b_hh']
B_V = src['B_V']
B_c = src['B_c']

# Load recorded states for importance computation
pass1 = np.load('/work/pass_1.npz')
A_state = pass1['A__state']  # (8,256,64)
B_state = pass1['B__state']

H_src = 64
n, T, _ = A_state.shape

# Compute mean and second moment of hidden states
A_h_flat = A_state.reshape(-1, H_src)
B_h_flat = B_state.reshape(-1, H_src)
A_mean_h = np.mean(A_h_flat, axis=0)
B_mean_h = np.mean(B_h_flat, axis=0)
A_var_h = np.var(A_h_flat, axis=0)
B_var_h = np.var(B_h_flat, axis=0)
A_second_moment = np.mean(A_h_flat**2, axis=0)
B_second_moment = np.mean(B_h_flat**2, axis=0)

# Compute importance for each unit: gate influence + output influence
def importance(W_hh, V, second_moment, var):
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

A_imp = importance(A_W_hh, A_V, A_second_moment, A_var_h)
B_imp = importance(B_W_hh, B_V, B_second_moment, B_var_h)

# Select top K_A and K_B units
K_A = 22
K_B = 22
A_order = np.argsort(-A_imp)
B_order = np.argsort(-B_imp)
S_A = np.sort(A_order[:K_A])  # indices in original A (0..63)
S_B = np.sort(B_order[:K_B])  # indices in original B (0..63)

print("Selected A units:", S_A)
print("Selected B units:", S_B)

# Build merged weights
H_new = K_A + K_B  # 44
# Indices mapping: A units -> 0..K_A-1, B units -> K_A..H_new-1
# We'll construct W_ih (3*H_new, 8), W_hh (3*H_new, H_new), b_ih (3*H_new), b_hh (3*H_new), V (8, H_new), c (8,)

W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

# Helper: for a source, given its weight matrices (W_ih_src, W_hh_src, etc.), selected indices S, target unit offset 'start', 
# fill the new arrays.
def fill_source(W_ih_src, W_hh_src, b_ih_src, b_hh_src, V_src, c_src, S, start, K, is_A):
    H_src = 64
    # S contains K indices (0..63)
    # Fill W_ih for r, z, n
    for gate, row_offset in [('r', 0), ('z', H_src), ('n', 2*H_src)]:
        src_rows = row_offset + S  # indices in source W_ih
        if gate == 'r':
            dst_rows = start + np.arange(K)
        elif gate == 'z':
            dst_rows = H_new + start + np.arange(K)
        else:  # n
            dst_rows = 2*H_new + start + np.arange(K)
        W_ih_new[dst_rows, :] = W_ih_src[src_rows, :]
        b_ih_new[dst_rows] = b_ih_src[src_rows]
        # For W_hh: need to select rows S and columns S
        # source W_hh for this gate is (H_src, H_src) at rows row_offset:row_offset+H_src
        W_gate_src = W_hh_src[row_offset:row_offset+H_src, :]  # (64, 64)
        # Select rows S and columns S
        W_gate_sub = W_gate_src[S[:, None], S[None, :]]  # (K, K)  (need to index correctly)
        # Actually, S is 1D array of indices. W_gate_src[np.ix_(S, S)] works.
        W_sub = W_gate_src[np.ix_(S, S)]
        W_hh_new[np.ix_(dst_rows, start + np.arange(K))] = W_sub
        b_hh_new[dst_rows] = b_hh_src[src_rows]
    
    # Fill V: for A, outputs 0..3; for B, outputs 4..7
    if is_A:
        out_rows = slice(0, 4)
        c_new[0:4] = c_src
    else:
        out_rows = slice(4, 8)
        c_new[4:8] = c_src
    V_new[out_rows, start:start+K] = V_src[:, S]

# Fill A
fill_source(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, S_A, 0, K_A, is_A=True)
# Fill B
fill_source(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, S_B, K_A, K_B, is_A=False)

# Compute bias corrections for output (c) due to dropped units
# For A: the missing output contribution from dropped units is A_V[:, dropped] @ h_dropped.
# We can estimate the mean of this over time and add to c_A.
def output_bias_correction(V, c, S, mean_h):
    all_indices = np.arange(V.shape[1])
    dropped = np.setdiff1d(all_indices, S)
    if len(dropped) > 0:
        correction = V[:, dropped] @ mean_h[dropped]
        return c + correction
    return c

A_c_corr = output_bias_correction(A_V, A_c, S_A, A_mean_h)
B_c_corr = output_bias_correction(B_V, B_c, S_B, B_mean_h)
c_new[0:4] = A_c_corr
c_new[4:8] = B_c_corr
print("A c correction:", A_c_corr - A_c)
print("B c correction:", B_c_corr - B_c)

# Also compute bias corrections for gate biases (b_ih and b_hh) to account for mean contribution of dropped units.
# For each kept unit i in source, the original gate pre-activation includes sum_{j} W[i,j] h_j.
# We will add sum_{j dropped} W[i,j] * mean_h[j] to the bias.
def gate_bias_correction(W_hh_src, b_ih_src, b_hh_src, S, mean_h):
    H_src = 64
    all_indices = np.arange(H_src)
    dropped = np.setdiff1d(all_indices, S)
    # We'll correct both b_ih and b_hh by splitting the correction? 
    # The pre-activation is: W_ih x + b_ih + W_hh h + b_hh.
    # The term involving h is W_hh h + b_hh. The bias b_ih is separate. 
    # Actually, the equation is: r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr). 
    # So the recurrent contribution is W_hr h + b_hr. We can absorb the dropped unit mean into b_hr.
    # Similarly for z and n.
    # So we'll adjust b_hh_src for the kept units.
    b_hh_corr = b_hh_src.copy()
    for gate, offset in [('r', 0), ('z', H_src), ('n', 2*H_src)]:
        W_gate = W_hh_src[offset:offset+H_src, :]  # (64,64)
        # For each kept unit i in S, add sum_{j in dropped} W_gate[i,j] * mean_h[j]
        for idx, i in enumerate(S):
            correction = np.dot(W_gate[i, dropped], mean_h[dropped])
            b_hh_corr[offset + i] += correction
    return b_hh_corr

# We need to apply these corrections to the new b_hh array. We already copied b_hh_src for selected rows.
# We'll recompute b_hh_new with corrections.
# We can compute the corrected b_hh for A and B and then assign.
A_b_hh_corr = gate_bias_correction(A_W_hh, A_b_ih, A_b_hh, S_A, A_mean_h)
B_b_hh_corr = gate_bias_correction(B_W_hh, B_b_ih, B_b_hh, S_B, B_mean_h)

# Re-fill b_hh with corrected versions
# A part:
for gate, offset in [('r', 0), ('z', 64), ('n', 128)]:
    src_rows = offset + S_A
    if gate == 'r':
        dst_rows = np.arange(K_A)
    elif gate == 'z':
        dst_rows = H_new + np.arange(K_A)
    else:
        dst_rows = 2*H_new + np.arange(K_A)
    b_hh_new[dst_rows] = A_b_hh_corr[src_rows]

# B part:
for gate, offset in [('r', 0), ('z', 64), ('n', 128)]:
    src_rows = offset + S_B
    if gate == 'r':
        dst_rows = K_A + np.arange(K_B)
    elif gate == 'z':
        dst_rows = H_new + K_A + np.arange(K_B)
    else:
        dst_rows = 2*H_new + K_A + np.arange(K_B)
    b_hh_new[dst_rows] = B_b_hh_corr[src_rows]

# Note: We did not correct b_ih because the input part is independent of h. But the n gate also has r * (W_hn h + b_hn). The mean correction for that is more complex. We'll leave it for now.

# Check shapes
print("W_ih_new:", W_ih_new.shape)
print("W_hh_new:", W_hh_new.shape)
print("b_ih_new:", b_ih_new.shape)
print("b_hh_new:", b_hh_new.shape)
print("V_new:", V_new.shape)
print("c_new:", c_new.shape)

# Save to answer
np.savez('/work/answer.npz', W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
print("Saved /work/answer.npz")
