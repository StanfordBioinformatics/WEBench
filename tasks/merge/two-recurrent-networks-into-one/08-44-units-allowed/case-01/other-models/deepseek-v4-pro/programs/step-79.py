# WHY: Compute typical n-gate pre-activations for compressed units using true plastic states and open-loop compressed states.
import numpy as np

# Load pass 1 data
data1 = np.load('/work/pass_1.npz')
A_state = data1['A__state']
B_state = data1['B__state']
X = np.load('/work/inputs8.npy')

# Load current answer GRU
ans = np.load('/work/answer.npz')
W_ih = ans['W_ih']
W_hh = ans['W_hh']
b_ih = ans['b_ih']
b_hh = ans['b_hh']
V = ans['V']
c = ans['c']

H = 44
# Layout from the saved GRU: A plastic 0..11, A compressed 12..21, B plastic 22..33, B compressed 34..43
# Let's deduce from the saved file: we need to know the indices.
# From build_merged_gru_drop:
# A_pl_start = 0, P_A = 12 -> 0..11
# A_comp_start = 12, K_A = 10 -> 12..21
# B_pl_start = 22, P_B = 12 -> 22..33
# B_comp_start = 34, K_B = 10 -> 34..43

A_pl_start = 0
A_comp_start = 12
B_pl_start = 22
B_comp_start = 34
K_A = 10
K_B = 10
P_A = 12
P_B = 12

# Get true plastic states
plastic_A = [ 4,  9, 14, 16, 18, 19, 20, 21, 23, 24, 29, 35, 54, 59, 61, 63]
plastic_B = [ 3, 13, 21, 24, 25, 28, 31, 32, 34, 39, 42, 46, 50, 52, 58, 62]
# We dropped some: A dropped 20,19,4,35 -> remaining: [4,9,14,16,18,21,23,24,29,54,59,61,63]? Wait we need to check.
# Let's just extract from the state using the indices we used for drop.
drop_A = [20, 19, 4, 35]
drop_B = [52, 13, 58, 50]
plastic_A_kept = [u for u in plastic_A if u not in drop_A]
plastic_B_kept = [u for u in plastic_B if u not in drop_B]
print(f"Kept A plastic: {plastic_A_kept}")
print(f"Kept B plastic: {plastic_B_kept}")

# True states for kept plastic
H_P_A = A_state[:, :, plastic_A_kept].reshape(-1, len(plastic_A_kept))
H_P_B = B_state[:, :, plastic_B_kept].reshape(-1, len(plastic_B_kept))
N = H_P_A.shape[0]

# Simulate open-loop compressed dynamics using the GRU's own weights
# Extract compressed unit n-gate weights
W_n_ih_A = W_ih[2*H:3*H][A_comp_start:A_comp_start+K_A]  # (10,8)
W_n_hh_A = W_hh[2*H:3*H][A_comp_start:A_comp_start+K_A]  # (10,44)
b_n_ih_A = b_ih[2*H:3*H][A_comp_start:A_comp_start+K_A]  # (10,)
b_n_hh_A = b_hh[2*H:3*H][A_comp_start:A_comp_start+K_A]  # (10,)

W_n_ih_B = W_ih[2*H:3*H][B_comp_start:B_comp_start+K_B]
W_n_hh_B = W_hh[2*H:3*H][B_comp_start:B_comp_start+K_B]
b_n_ih_B = b_ih[2*H:3*H][B_comp_start:B_comp_start+K_B]
b_n_hh_B = b_hh[2*H:3*H][B_comp_start:B_comp_start+K_B]

# The n-gate pre-activation for compressed A at time t is:
# pre_t = W_n_ih_A @ x_t + b_n_ih_A + W_n_hh_A @ h_{t-1} + b_n_hh_A
# where h_{t-1} includes plastic A, plastic B, compressed A, compressed B states.
# In open-loop, we can use the true plastic states and the previously computed compressed states.
# Let's simulate the actual GRU update for compressed units (assuming r=1, z=0) using true plastic states as h_P, and updating h_comp recursively.
# This will give us the actual h_comp that the GRU would produce if the plastic states were exactly the true ones (open-loop).
# Then we can compute the pre-activations.

# Initialize
h_A = np.zeros((N, K_A))
h_B = np.zeros((N, K_B))
# Build full h vector for previous step
h_prev = np.zeros(H)
for t in range(N):
    s = t // 256
    step = t % 256
    x_t = X[s, step]
    h_prev[A_pl_start:A_pl_start+P_A] = H_P_A[t]
    h_prev[B_pl_start:B_pl_start+P_B] = H_P_B[t]
    # Compressed states are from previous step (already computed)
    h_prev[A_comp_start:A_comp_start+K_A] = h_A[t-1] if t>0 else 0
    h_prev[B_comp_start:B_comp_start+K_B] = h_B[t-1] if t>0 else 0
    
    # n-gate for compressed A
    pre_A = W_n_ih_A @ x_t + b_n_ih_A + W_n_hh_A @ h_prev + b_n_hh_A
    # In GRU, n_t = tanh(pre_t), and h_t = (1-z_t)*n_t + z_t*h_{t-1}. Since z=0, h_t = n_t = tanh(pre_t).
    # So the next compressed state is tanh(pre_A)
    h_A[t] = np.tanh(pre_A)
    
    # n-gate for compressed B
    pre_B = W_n_ih_B @ x_t + b_n_ih_B + W_n_hh_B @ h_prev + b_n_hh_B
    h_B[t] = np.tanh(pre_B)

# Now compute the pre-activations for all t
pre_A_all = np.zeros((N, K_A))
pre_B_all = np.zeros((N, K_B))
h_prev = np.zeros(H)
for t in range(N):
    s = t // 256
    step = t % 256
    x_t = X[s, step]
    h_prev[A_pl_start:A_pl_start+P_A] = H_P_A[t]
    h_prev[B_pl_start:B_pl_start+P_B] = H_P_B[t]
    h_prev[A_comp_start:A_comp_start+K_A] = h_A[t-1] if t>0 else 0
    h_prev[B_comp_start:B_comp_start+K_B] = h_B[t-1] if t>0 else 0
    pre_A_all[t] = W_n_ih_A @ x_t + b_n_ih_A + W_n_hh_A @ h_prev + b_n_hh_A
    pre_B_all[t] = W_n_ih_B @ x_t + b_n_ih_B + W_n_hh_B @ h_prev + b_n_hh_B

print("Open-loop pre-activation statistics for compressed A units:")
for i in range(K_A):
    vals = pre_A_all[:, i]
    print(f"  unit {i}: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}, min={np.min(vals):.4f}, max={np.max(vals):.4f}, fraction_saturated={np.mean(np.abs(vals) > 3):.4f}")

print("\nOpen-loop pre-activation statistics for compressed B units:")
for i in range(K_B):
    vals = pre_B_all[:, i]
    print(f"  unit {i}: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}, min={np.min(vals):.4f}, max={np.max(vals):.4f}, fraction_saturated={np.mean(np.abs(vals) > 3):.4f}")

# Also compute the output using these open-loop compressed states
# Output for A: V[0:4] @ h (full state) + c[0:4]
V_A = V[0:4]
c_A = c[0:4]
y_A_ol = np.zeros((N, 4))
h_full = np.zeros((N, H))
h_full[:, A_pl_start:A_pl_start+P_A] = H_P_A
h_full[:, B_pl_start:B_pl_start+P_B] = H_P_B
h_full[:, A_comp_start:A_comp_start+K_A] = h_A
h_full[:, B_comp_start:B_comp_start+K_B] = h_B
for t in range(N):
    y_A_ol[t] = V_A @ h_full[t] + c_A

y_A_true = data1['A__outputs'].reshape(-1, 4)
mse = np.mean(np.sum((y_A_ol - y_A_true)**2, axis=1))
y_mean = np.mean(y_A_true, axis=0)
denom = np.mean(np.sum((y_A_true - y_mean)**2, axis=1))
E_A_ol = np.sqrt(mse / denom)
print(f"\nOpen-loop E_A (with tanh, using true plastic): {E_A_ol:.6f}")

# Now, what if we instead use the linear approximation (no tanh)? Compare.
# The linear approximation is h_A_lin = pre_A (since tanh(x) ≈ x). Let's compute that error.
h_A_lin = pre_A_all
h_B_lin = pre_B_all
h_full_lin = np.zeros((N, H))
h_full_lin[:, A_pl_start:A_pl_start+P_A] = H_P_A
h_full_lin[:, B_pl_start:B_pl_start+P_B] = H_P_B
h_full_lin[:, A_comp_start:A_comp_start+K_A] = h_A_lin
h_full_lin[:, B_comp_start:B_comp_start+K_B] = h_B_lin
y_A_lin = np.zeros((N, 4))
for t in range(N):
    y_A_lin[t] = V_A @ h_full_lin[t] + c_A
mse_lin = np.mean(np.sum((y_A_lin - y_A_true)**2, axis=1))
E_A_lin = np.sqrt(mse_lin / denom)
print(f"Open-loop E_A (linear, no tanh): {E_A_lin:.6f}")
