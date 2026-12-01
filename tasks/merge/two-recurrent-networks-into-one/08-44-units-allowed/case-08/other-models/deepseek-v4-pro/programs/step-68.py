# WHY: Analyze the gate statistics of each unit to classify them into memory (high z) vs transient (low z). This may guide which units to keep.
import numpy as np

pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
inputs1 = np.load('/work/inputs.npy')
inputs4 = np.load('/work/inputs2.npy')

A_state = np.concatenate([pass1['A__state'], pass4['A__state']], axis=0)  # (16,256,64)
B_state = np.concatenate([pass1['B__state'], pass4['B__state']], axis=0)
inputs = np.concatenate([inputs1, inputs4], axis=0)

n, T, H = A_state.shape

# Prepare h_prev
A_h_prev = np.concatenate([np.zeros((n,1,H)), A_state[:, :-1, :]], axis=1)
B_h_prev = np.concatenate([np.zeros((n,1,H)), B_state[:, :-1, :]], axis=1)

# Source weights
src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))

def compute_gate_stats(W_ih, W_hh, b_ih, b_hh, h_prev, inputs):
    H = 64
    x_flat = inputs.reshape(-1, 8)  # (N,8)
    hp_flat = h_prev.reshape(-1, H)  # (N,64)
    # Compute gates
    pre_r = (np.dot(x_flat, W_ih[:H].T) + b_ih[:H] + np.dot(hp_flat, W_hh[:H].T) + b_hh[:H])
    pre_z = (np.dot(x_flat, W_ih[H:2*H].T) + b_ih[H:2*H] + np.dot(hp_flat, W_hh[H:2*H].T) + b_hh[H:2*H])
    r = sigmoid(pre_r)
    z = sigmoid(pre_z)
    return r, z

r_A, z_A = compute_gate_stats(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_h_prev, inputs)
r_B, z_B = compute_gate_stats(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_h_prev, inputs)

# For each unit, compute mean and std of z and r
z_A_mean = np.mean(z_A, axis=0)
z_A_std = np.std(z_A, axis=0)
r_A_mean = np.mean(r_A, axis=0)
z_B_mean = np.mean(z_B, axis=0)
z_B_std = np.std(z_B, axis=0)

# Print top units by mean z (memory)
print("A units sorted by mean z (top 30):")
order_A = np.argsort(-z_A_mean)
for i in range(30):
    idx = order_A[i]
    print(f"  unit {idx}: z_mean={z_A_mean[idx]:.4f}, z_std={z_A_std[idx]:.4f}, r_mean={r_A_mean[idx]:.4f}")

print("\nB units sorted by mean z (top 30):")
order_B = np.argsort(-z_B_mean)
for i in range(30):
    idx = order_B[i]
    print(f"  unit {idx}: z_mean={z_B_mean[idx]:.4f}, z_std={z_B_std[idx]:.4f}, r_mean={r_A_mean[idx]:.4f}")
