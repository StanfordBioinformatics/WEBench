# WHY: Diagnose the closed-loop error by comparing the GRU's compressed states with the expected open-loop compressed states.
import numpy as np

# Load pass 9 data (GRU state)
data9 = np.load('/work/pass_9.npz')
answer_state = data9['answer__state']  # (8,256,44)
answer_new = data9['answer__new_gate']  # n-gate values
answer_r = data9['answer__reset_gate']
answer_z = data9['answer__update_gate']

# Load pass 1 for true A and B states
data1 = np.load('/work/pass_1.npz')
A_state = data1['A__state']  # (8,256,64)
B_state = data1['B__state']

# Load the answer GRU weights (from pass 10? Actually pass 9 used a different config, let's load the answer.npz that was used for pass 9)
# We saved it before pass 9. Let's load the current answer.npz (which is the balanced truncation one from pass 10? Actually pass 9 was before pass 10. The file /work/answer.npz currently contains the pass 10 balanced truncation GRU. But pass 9 was run on the weighted PCA with K=12. We need to know which GRU produced pass 9. 
# We can check by looking at the timestamps, but easier: load the pass 9 answer from the pass itself? The execute command saved the outputs but not the network. We can reconstruct the GRU that was used for pass 9 by re-running the build script that we did right before pass 9. That was the one with weight_B=2.0, regular PCA, K=12, all plastic. Let's rebuild that and analyze.

# Actually, let's just analyze the balanced truncation GRU (pass 10) first, since we have its state? Pass 10 only returned outputs. We need state. Let's request state for pass 10 GRU.
print("We need to run the current GRU with state return to analyze. But we have limited passes. Let's instead compute the expected open-loop compressed states using the true plastic states and the reduced matrices from the balanced truncation, and compare with the true non-plastic outputs.")
print("Then we can estimate the closed-loop error propagation.")

# Load the answer.npz (balanced truncation GRU)
ans = np.load('/work/answer.npz')
W_ih = ans['W_ih']
W_hh = ans['W_hh']
b_ih = ans['b_ih']
b_hh = ans['b_hh']
V = ans['V']
c = ans['c']

H = 44
# Layout: A plastic 0..15, B plastic 16..31, Compressed 32..43
A_pl_start = 0
B_pl_start = 16
Comp_start = 32
K_comp = 12
P_A = 16
P_B = 16

# Extract compressed n-gate weights
W_n_ih_comp = W_ih[2*H:3*H][Comp_start:Comp_start+K_comp]  # (12,8)
W_n_hh_comp = W_hh[2*H:3*H][Comp_start:Comp_start+K_comp]  # (12,44)
b_n_ih_comp = b_ih[2*H:3*H][Comp_start:Comp_start+K_comp]  # (12,)
b_n_hh_comp = b_hh[2*H:3*H][Comp_start:Comp_start+K_comp]  # (12,)

# The n-gate pre-activation is: pre = W_n_ih x + b_n_ih + W_n_hh h + b_n_hh
# Since r=1, z=0, h_comp = tanh(pre). If pre is small, h_comp ≈ pre.
# The dynamics should be: h_comp_t = A_red h_comp_{t-1} + B_red_x x_t + B_red_PA h^A_{t-1} + B_red_PB h^B_{t-1} + c_red
# Where A_red = W_n_hh_comp[:, Comp_start:Comp_start+K_comp] (12x12)
# B_red_x = W_n_ih_comp
# B_red_PA = W_n_hh_comp[:, A_pl_start:A_pl_start+P_A]
# B_red_PB = W_n_hh_comp[:, B_pl_start:B_pl_start+P_B]
# c_red = b_n_ih_comp (since b_n_hh=0)

A_red_extract = W_n_hh_comp[:, Comp_start:Comp_start+K_comp]
B_red_x_extract = W_n_ih_comp
B_red_PA_extract = W_n_hh_comp[:, A_pl_start:A_pl_start+P_A]
B_red_PB_extract = W_n_hh_comp[:, B_pl_start:B_pl_start+P_B]
c_red_extract = b_n_ih_comp

# Now compute the true non-plastic states projected onto the same basis?
# Actually, we need the basis T_A, T_B from the balanced truncation to compare.
# But we didn't save them. We can recompute them by rebuilding the balanced truncation.
# Instead, let's just simulate the compressed dynamics using the true plastic states from pass 1, and compare with the actual GRU's compressed states from pass 9? We don't have pass 9 state for this GRU.
# Let's just run a quick simulation of the compressed dynamics (open-loop) and see what the compressed states would be if plastic states were true.
X = np.load('/work/inputs8.npy')  # (8,256,8)
# True plastic states for A and B
plastic_A = [ 4,  9, 14, 16, 18, 19, 20, 21, 23, 24, 29, 35, 54, 59, 61, 63]
plastic_B = [ 3, 13, 21, 24, 25, 28, 31, 32, 34, 39, 42, 46, 50, 52, 58, 62]
H_P_A_true = A_state[:, :, plastic_A].reshape(-1, 16)  # (N, 16)
H_P_B_true = B_state[:, :, plastic_B].reshape(-1, 16)
N = H_P_A_true.shape[0]
T_len = 256

# Simulate open-loop compressed dynamics
Z_open = np.zeros((N, K_comp))
z = np.zeros(K_comp)
for t in range(N):
    s = t // T_len
    step = t % T_len
    x_t = X[s, step]
    h_pa = H_P_A_true[t]
    h_pb = H_P_B_true[t]
    # Update: z_next = A_red z + B_red_x x + B_red_PA h_pa + B_red_PB h_pb + c_red
    z_next = A_red_extract @ z + B_red_x_extract @ x_t + B_red_PA_extract @ h_pa + B_red_PB_extract @ h_pb + c_red_extract
    Z_open[t] = z_next
    z = z_next  # note: z is used as state for next step; in GRU, h_t = tanh(pre_t), and pre_t depends on h_{t-1}. So z here corresponds to h_comp_t? Actually, in GRU: h_t = n_t (since z=0). n_t = tanh(pre_t). pre_t = W_in x_t + b_in + r * (W_hh h_{t-1} + b_hh). With r=1, b_hh=0, we have pre_t = W_in x_t + b_in + W_hh h_{t-1}. So h_t = tanh(pre_t). In our linear approximation, we assume tanh(pre) ≈ pre. So h_t ≈ W_in x_t + b_in + W_hh h_{t-1}. That matches the update above if we set z = h_{t-1}. But careful: in the simulation, I did z_next = A_red z + ... where z is the previous state (h_{t-1}), and then set z = z_next. That means at time t, the state is z (which was computed at the previous step). For the first step, z=0 is h_0. So the state at step t is Z_open[t-1]? Actually, the loop sets Z_open[t] = z_next, and then z = z_next for next iteration. So Z_open[t] is the state h_t (after tanh, approx pre_t). Let's check: at t=0, z=0, compute z_next = A_red*0 + ... = pre_1, Z_open[0] = pre_1, z = pre_1. At t=1, z = pre_1 (which is h_1), compute z_next = A_red*h_1 + ... = pre_2. So Z_open[t] = pre_{t+1} = h_{t+1}. That's fine.

# Now, we don't have the true reduced states to compare, but we can compute the output using Z_open and the output matrices from the GRU.
# Output matrices for A: V[0:4, A_pl_start:A_pl_start+P_A] and V[0:4, Comp_start:Comp_start+K_comp]
V_out_A_comp = V[0:4, Comp_start:Comp_start+K_comp]  # (4,12)
V_out_A_plastic = V[0:4, A_pl_start:A_pl_start+P_A]  # (4,16)
c_A = c[0:4]

# Output from open-loop compressed states
Y_A_open = Z_open @ V_out_A_comp.T + H_P_A_true @ V_out_A_plastic.T + c_A

# True A output
A_out_true = data1['A__outputs'].reshape(-1, 4)
mse_open = np.mean(np.sum((Y_A_open - A_out_true)**2, axis=1))
y_mean_A = np.mean(A_out_true, axis=0)
denom_A = np.mean(np.sum((A_out_true - y_mean_A)**2, axis=1))
E_A_open = np.sqrt(mse_open / denom_A)
print(f"Open-loop E_A (using true plastic states): {E_A_open:.6f}")

# Now, what are the actual compressed states in the GRU? We need to run the GRU and get state.
# We already did pass 10 but didn't get state. Let's do a new execute with state return.
# But first, let's compute the expected compressed states from the true non-plastic states using the same basis.
# The balanced truncation gave T_A (48x12) such that x_tilde_N_A ≈ T_A @ z_t. But we didn't save T_A.
# Let's recompute the balanced truncation to get the basis and compare.
print("We need to recompute the balanced truncation to get the basis T_A and T_B.")
# We'll do that in the next step.
