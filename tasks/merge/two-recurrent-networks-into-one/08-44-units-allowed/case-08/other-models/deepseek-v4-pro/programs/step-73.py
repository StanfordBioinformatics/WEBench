# WHY: Test linearity of the GRU dynamics around the fixed point using recorded data.
import numpy as np

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize_gru_full(W_ih, W_hh, b_ih, b_hh, V, c):
    H = W_ih.shape[0] // 3
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]; b_iz = b_ih[H:2*H]; b_in = b_ih[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    
    # Find fixed point
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        if np.max(np.abs(h_new - h)) < 1e-12:
            break
        h = h_new
    
    # Compute Jacobians numerically
    eps = 1e-6
    A = np.zeros((H, H))
    B = np.zeros((H, 8))
    x0 = np.zeros(8)
    for j in range(H):
        hp = h.copy(); hp[j] += eps
        r_p = sigmoid(b_ir + W_ir @ x0 + W_hr @ hp + b_hr)
        z_p = sigmoid(b_iz + W_iz @ x0 + W_hz @ hp + b_hz)
        n_p = tanh(b_in + W_in @ x0 + r_p * (W_hn @ hp + b_hn))
        Fp = (1 - z_p) * n_p + z_p * hp
        hm = h.copy(); hm[j] -= eps
        r_m = sigmoid(b_ir + W_ir @ x0 + W_hr @ hm + b_hr)
        z_m = sigmoid(b_iz + W_iz @ x0 + W_hz @ hm + b_hz)
        n_m = tanh(b_in + W_in @ x0 + r_m * (W_hn @ hm + b_hn))
        Fm = (1 - z_m) * n_m + z_m * hm
        A[:, j] = (Fp - Fm) / (2*eps)
    for j in range(8):
        xp = x0.copy(); xp[j] = eps
        r_p = sigmoid(b_ir + W_ir @ xp + W_hr @ h + b_hr)
        z_p = sigmoid(b_iz + W_iz @ xp + W_hz @ h + b_hz)
        n_p = tanh(b_in + W_in @ xp + r_p * (W_hn @ h + b_hn))
        Fp = (1 - z_p) * n_p + z_p * h
        xm = x0.copy(); xm[j] = -eps
        r_m = sigmoid(b_ir + W_ir @ xm + W_hr @ h + b_hr)
        z_m = sigmoid(b_iz + W_iz @ xm + W_hz @ h + b_hz)
        n_m = tanh(b_in + W_in @ xm + r_m * (W_hn @ h + b_hn))
        Fm = (1 - z_m) * n_m + z_m * h
        B[:, j] = (Fp - Fm) / (2*eps)
    return A, B, h

src = np.load('/work/_public.npz')
A_A, B_A, h_A = linearize_gru_full(src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'], src['A_V'], src['A_c'])
A_B, B_B, h_B = linearize_gru_full(src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'], src['B_V'], src['B_c'])

# Load data
pass1 = np.load('/work/pass_1.npz')
inputs1 = np.load('/work/inputs.npy')
A_state = pass1['A__state']
B_state = pass1['B__state']
n, T, _ = A_state.shape

# Build h_prev
A_h_prev = np.concatenate([np.zeros((n,1,64)), A_state[:, :-1, :]], axis=1)  # (8,256,64)
B_h_prev = np.concatenate([np.zeros((n,1,64)), B_state[:, :-1, :]], axis=1)

# Linear prediction
A_h_lin = np.zeros_like(A_state)
B_h_lin = np.zeros_like(B_state)
for t in range(T):
    x_t = inputs1[:, t, :]  # (8,8)
    h_prev_A = A_h_prev[:, t, :]  # (8,64)
    h_prev_B = B_h_prev[:, t, :]
    # Linear prediction
    A_h_lin[:, t, :] = h_A + (h_prev_A - h_A) @ A_A.T + x_t @ B_A.T
    B_h_lin[:, t, :] = h_B + (h_prev_B - h_B) @ A_B.T + x_t @ B_B.T

# Error
A_err = A_state - A_h_lin
B_err = B_state - B_h_lin
# Normalized RMS
A_rms = np.sqrt(np.mean(A_err**2)) / np.sqrt(np.mean(A_state**2))
B_rms = np.sqrt(np.mean(B_err**2)) / np.sqrt(np.mean(B_state**2))
print(f"A linearization RMS relative error: {A_rms:.6f}")
print(f"B linearization RMS relative error: {B_rms:.6f}")

# Also output error from linearized system
A_out_lin = np.tensordot(A_h_lin, src['A_V'].T, axes=1) + src['A_c']
B_out_lin = np.tensordot(B_h_lin, src['B_V'].T, axes=1) + src['B_c']
A_out_true = pass1['A__outputs']
B_out_true = pass1['B__outputs']
def compute_error(pred, true):
    true_flat = true.reshape(-1, true.shape[-1])
    pred_flat = pred.reshape(-1, pred.shape[-1])
    mean_true = np.mean(true_flat, axis=0)
    num = np.sum((pred_flat - true_flat)**2)
    den = np.sum((true_flat - mean_true)**2)
    return np.sqrt(num/den) if den>0 else 0
print(f"A linearized output error: {compute_error(A_out_lin, A_out_true):.6f}")
print(f"B linearized output error: {compute_error(B_out_lin, B_out_true):.6f}")
