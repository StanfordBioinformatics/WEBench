# WHY: Build a combined GRU (128 units) from A and B, project to K=44 using uncentered PCA, then compute corrections by regressing the residual of gate pre-activations on reduced state and input, using recorded states from 16 sequences.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

# Load recorded states and inputs from pass1 and pass4 (16 sequences)
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
A_out = np.concatenate([pass1['A__outputs'], pass4['A__outputs']], axis=0)
B_out = np.concatenate([pass1['B__outputs'], pass4['B__outputs']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)  # (16,256,8)

n, T, _ = A_state.shape
H_src = 64
H_comb = 128
N = n * T

# Build combined full state: [h_A; h_B] (16,256,128)
h_comb = np.concatenate([A_state, B_state], axis=2)  # (16,256,128)

# Prepare h_prev for combined (shifted, with initial zeros)
h_prev_comb = np.concatenate([np.zeros((n,1,H_comb)), h_comb[:, :-1, :]], axis=1)  # (16,256,128)

# Flatten
x_flat = inputs.reshape(N, 8)
h_flat = h_comb.reshape(N, H_comb)
hp_flat = h_prev_comb.reshape(N, H_comb)

# PCA on uncentered h_prev? Let's use h_prev since that's what enters the gates. We'll use uncentered.
# Actually, we should use the same basis for both h and h_prev; they are similar. Let's do PCA on h_flat (the state).
U, S, Vt = np.linalg.svd(h_flat, full_matrices=False)
# Vt is (128, 128)
K = 44
Q = Vt[:K, :].T  # (128, K)
P = Q.T  # (K, 128)

# Compute true reduced states z_t = P @ h_t (since uncentered, no mean subtraction)
z_true = (h_flat @ Q)  # (N, K)  because Q is orthonormal, P = Q^T, so z = h @ Q
z_prev_true = (hp_flat @ Q)  # (N, K)

# Build combined full GRU parameters (128 units)
# We'll build them as before
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']

W_ih_full = np.zeros((3*H_comb, 8))
W_hh_full = np.zeros((3*H_comb, H_comb))
b_ih_full = np.zeros(3*H_comb)
b_hh_full = np.zeros(3*H_comb)

for gate, offset_src, offset_dst in [('r', 0, 0), ('z', H_src, H_comb), ('n', 2*H_src, 2*H_comb)]:
    # A part
    W_ih_full[offset_dst:offset_dst+H_src] = A_W_ih[offset_src:offset_src+H_src]
    W_hh_full[offset_dst:offset_dst+H_src, :H_src] = A_W_hh[offset_src:offset_src+H_src, :]
    b_ih_full[offset_dst:offset_dst+H_src] = A_b_ih[offset_src:offset_src+H_src]
    b_hh_full[offset_dst:offset_dst+H_src] = A_b_hh[offset_src:offset_src+H_src]
    # B part
    W_ih_full[offset_dst+H_src:offset_dst+2*H_src] = B_W_ih[offset_src:offset_src+H_src]
    W_hh_full[offset_dst+H_src:offset_dst+2*H_src, H_src:2*H_src] = B_W_hh[offset_src:offset_src+H_src, :]
    b_ih_full[offset_dst+H_src:offset_dst+2*H_src] = B_b_ih[offset_src:offset_src+H_src]
    b_hh_full[offset_dst+H_src:offset_dst+2*H_src] = B_b_hh[offset_src:offset_src+H_src]

V_full = np.zeros((8, H_comb))
V_full[:4, :H_src] = src['A_V']
V_full[4:, H_src:2*H_src] = src['B_V']
c_full = np.zeros(8)
c_full[:4] = src['A_c']
c_full[4:] = src['B_c']

# Compute true full gate pre-activations for the combined GRU using recorded h_prev and inputs
# r gate
pre_r_full = (x_flat @ W_ih_full[:H_comb].T + b_ih_full[:H_comb] 
              + hp_flat @ W_hh_full[:H_comb].T + b_hh_full[:H_comb])  # (N, 128)
pre_z_full = (x_flat @ W_ih_full[H_comb:2*H_comb].T + b_ih_full[H_comb:2*H_comb] 
              + hp_flat @ W_hh_full[H_comb:2*H_comb].T + b_hh_full[H_comb:2*H_comb])
# n gate inner term (W_hn h + b_hn)
inner_n_full = hp_flat @ W_hh_full[2*H_comb:3*H_comb].T + b_hh_full[2*H_comb:3*H_comb]  # (N, 128)
# r gate values
r_full = sigmoid(pre_r_full)
# n gate pre-activation
pre_n_full = (x_flat @ W_ih_full[2*H_comb:3*H_comb].T + b_ih_full[2*H_comb:3*H_comb] 
              + r_full * inner_n_full)

# Target reduced pre-activations: P @ pre_gate_full
target_r = pre_r_full @ Q  # (N, 128) @ (128, K) = (N, K)
target_z = pre_z_full @ Q
target_n = pre_n_full @ Q

# Initial reduced GRU parameters via projection
W_ih_red = np.zeros((3*K, 8))
W_hh_red = np.zeros((3*K, K))
b_ih_red = np.zeros(3*K)
b_hh_red = np.zeros(3*K)
V_red = V_full @ Q
c_red = c_full.copy()

for gate, offset_src, offset_dst in [('r', 0, 0), ('z', H_comb, K), ('n', 2*H_comb, 2*K)]:
    W_ih_red[offset_dst:offset_dst+K] = P @ W_ih_full[offset_src:offset_src+H_comb]
    W_hh_red[offset_dst:offset_dst+K] = P @ W_hh_full[offset_src:offset_src+H_comb] @ Q
    b_ih_red[offset_dst:offset_dst+K] = P @ b_ih_full[offset_src:offset_src+H_comb]
    b_hh_red[offset_dst:offset_dst+K] = P @ b_hh_full[offset_src:offset_src+H_comb]

# Compute initial reduced GRU pre-activations using true z_prev and x
# r gate
pre_r_red_init = (x_flat @ W_ih_red[:K].T + b_ih_red[:K] 
                  + z_prev_true @ W_hh_red[:K].T + b_hh_red[:K])  # (N, K)
pre_z_red_init = (x_flat @ W_ih_red[K:2*K].T + b_ih_red[K:2*K] 
                  + z_prev_true @ W_hh_red[K:2*K].T + b_hh_red[K:2*K])
# n gate inner term
inner_n_red_init = z_prev_true @ W_hh_red[2*K:3*K].T + b_hh_red[2*K:3*K]
r_red_init = sigmoid(pre_r_red_init)
pre_n_red_init = (x_flat @ W_ih_red[2*K:3*K].T + b_ih_red[2*K:3*K] 
                  + r_red_init * inner_n_red_init)

# Residuals
res_r = target_r - pre_r_red_init
res_z = target_z - pre_z_red_init
res_n = target_n - pre_n_red_init

# Regress residuals on [z_prev, x, ones] to get corrections for r and z
# For n, the relationship is more complex because of r multiplication. We'll regress on [z_prev, x, ones] as well, hoping to capture the first-order effect.
# Actually, the residual for n depends on the full r, which we don't have in the reduced model. But we can still regress on the available variables.

# We'll do multi-output ridge regression (least squares) for each gate
def regress_correction(target, current, z_prev, x_flat, use_x=True):
    # We want to find Delta_W_hh, Delta_W_ih, Delta_b such that
    # target ≈ current + z_prev @ Delta_W_hh^T + x_flat @ Delta_W_ih^T + Delta_b
    # Actually, the correction is added to the pre-activation equation:
    # pre_new = (W_ih + Delta_W_ih) x + (W_hh + Delta_W_hh) z_prev + (b + Delta_b)
    # So residual = target - current = z_prev @ Delta_W_hh^T + x_flat @ Delta_W_ih^T + Delta_b
    # We can solve for Delta_W_hh, Delta_W_ih, Delta_b by least squares.
    # But note: the correction should be such that the new pre-activation is target.
    # So we want: z_prev @ A_h^T + x_flat @ A_x^T + b_corr = residual.
    # So we set up X = [z_prev, x_flat, ones] and Y = residual.
    N = z_prev.shape[0]
    if use_x:
        X = np.concatenate([z_prev, x_flat, np.ones((N,1))], axis=1)  # (N, K+8+1)
    else:
        X = np.concatenate([z_prev, np.ones((N,1))], axis=1)
    coeff = np.linalg.lstsq(X, residual, rcond=None)[0]  # (K+8+1, K) or (K+1, K)
    if use_x:
        A_h = coeff[:K, :].T  # (K, K)
        A_x = coeff[K:K+8, :].T  # (K, 8)
        b_corr = coeff[K+8, :]  # (K,)
    else:
        A_h = coeff[:K, :].T
        A_x = np.zeros((K, 8))
        b_corr = coeff[K, :]
    return A_h, A_x, b_corr

# Correct r gate
A_h_r, A_x_r, b_r = regress_correction(target_r, pre_r_red_init, z_prev_true, x_flat, True)
W_hh_red[:K] += A_h_r
W_ih_red[:K] += A_x_r
b_hh_red[:K] += b_r

# Correct z gate
A_h_z, A_x_z, b_z = regress_correction(target_z, pre_z_red_init, z_prev_true, x_flat, True)
W_hh_red[K:2*K] += A_h_z
W_ih_red[K:2*K] += A_x_z
b_hh_red[K:2*K] += b_z

# Correct n gate: we want to match target_n. The reduced n pre-activation depends on r_red as well, which itself will change after we correct r. 
# To be consistent, we could first correct r and z, then recompute r_red and inner_n_red with corrected weights, then regress the residual for n.
# Let's do that.

# Recompute r_red with corrected weights
pre_r_red_corr = (x_flat @ W_ih_red[:K].T + b_ih_red[:K] 
                  + z_prev_true @ W_hh_red[:K].T + b_hh_red[:K])
r_red_corr = sigmoid(pre_r_red_corr)
# Recompute inner_n with corrected weights? We haven't corrected n yet, so inner_n is still the initial.
inner_n_red_corr = z_prev_true @ W_hh_red[2*K:3*K].T + b_hh_red[2*K:3*K]
pre_n_red_corr = (x_flat @ W_ih_red[2*K:3*K].T + b_ih_red[2*K:3*K] 
                  + r_red_corr * inner_n_red_corr)

res_n_corr = target_n - pre_n_red_corr
# Regress residual for n on [z_prev, x, ones]? But note: the n gate also depends on r_red, which is a function of z_prev and x. The residual may have complex dependence.
# We'll still do linear regression.
A_h_n, A_x_n, b_n = regress_correction(target_n, pre_n_red_corr, z_prev_true, x_flat, True)
W_hh_red[2*K:3*K] += A_h_n
W_ih_red[2*K:3*K] += A_x_n
b_hh_red[2*K:3*K] += b_n

# Output correction: we want V_red z_true + c_red ≈ y_true.
y_true = np.concatenate([A_out.reshape(N,4), B_out.reshape(N,4)], axis=1)  # (N, 8)
y_red_init = z_true @ V_red.T + c_red  # (N, 8)
res_out = y_true - y_red_init
# Regress on z_true and ones
X_out = np.concatenate([z_true, np.ones((N,1))], axis=1)
coeff_out = np.linalg.lstsq(X_out, res_out, rcond=None)[0]  # (K+1, 8)
V_corr = coeff_out[:K, :].T  # (8, K)
c_corr = coeff_out[K, :]  # (8,)
V_red += V_corr
c_red += c_corr

# Save the corrected reduced GRU
np.savez('/work/pca_corrected_v2.npz', W_ih=W_ih_red, W_hh=W_hh_red, b_ih=b_ih_red, b_hh=b_hh_red, V=V_red, c=c_red)
print("Saved pca_corrected_v2.npz with K=44")
