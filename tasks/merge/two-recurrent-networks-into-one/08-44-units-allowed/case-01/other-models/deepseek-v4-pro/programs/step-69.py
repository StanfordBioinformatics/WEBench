# WHY: Implement balanced truncation for the combined non-plastic system (A and B) and build merged GRU.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

# Load data and arrays
data = np.load('/work/pass_1.npz')
A_state = data['A__state']
B_state = data['B__state']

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

def build_nonplastic_system(W_ih, W_hh, b_ih, b_hh, V):
    H = 64
    plastic, non_plastic = get_plastic_nonplastic(W_ih)
    K = len(non_plastic)
    P = len(plastic)
    
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    r0 = 1/(1+np.exp(-(b_ir+b_hr)))
    z0 = 1/(1+np.exp(-(b_iz+b_hz)))
    r0_N = r0[non_plastic]
    z0_N = z0[non_plastic]
    
    W_in_all = W_ih[2*H:3*H]
    W_hn_all = W_hh[2*H:3*H]
    b_in_all = b_ih[2*H:3*H]
    b_hn_all = b_hh[2*H:3*H]
    
    W_hn_NN = W_hn_all[non_plastic][:, non_plastic]
    W_hn_NP = W_hn_all[non_plastic][:, plastic]
    W_in_N = W_in_all[non_plastic]
    b_in_N = b_in_all[non_plastic]
    b_hn_N = b_hn_all[non_plastic]
    
    A_NN = np.diag(z0_N) + np.diag((1-z0_N)*r0_N) @ W_hn_NN
    A_NP = np.diag((1-z0_N)*r0_N) @ W_hn_NP
    B_N = np.diag(1-z0_N) @ W_in_N
    c_N = (1-z0_N)*(b_in_N + r0_N*b_hn_N)
    
    V_N = V[:, non_plastic]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PN = W_hr[plastic][:, non_plastic]
    W_hz_PN = W_hz[plastic][:, non_plastic]
    W_hn_PN = W_hn[plastic][:, non_plastic]
    C = np.vstack([V_N, W_hr_PN, W_hz_PN, W_hn_PN])  # (4+3P, K)
    
    B_aug = np.hstack([B_N, A_NP])  # (K, 8+P)
    
    return A_NN, B_aug, C, c_N, non_plastic, plastic, V_N

# Build systems for A and B
res_A = build_nonplastic_system(arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], arrays['A_V'])
res_B = build_nonplastic_system(arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], arrays['B_V'])

A_NN_A, B_aug_A, C_A, c_N_A, non_plastic_A, plastic_A, V_N_A = res_A
A_NN_B, B_aug_B, C_B, c_N_B, non_plastic_B, plastic_B, V_N_B = res_B

K_A = len(non_plastic_A)
K_B = len(non_plastic_B)
P_A = len(plastic_A)
P_B = len(plastic_B)

# Combined system
A_comb = np.block([[A_NN_A, np.zeros((K_A, K_B))],
                   [np.zeros((K_B, K_A)), A_NN_B]])  # (96,96)

# B_comb: inputs = [x (8); h_PA (P_A); h_PB (P_B)]
B_comb = np.zeros((K_A + K_B, 8 + P_A + P_B))
B_comb[:K_A, :8] = B_aug_A[:, :8]
B_comb[:K_A, 8:8+P_A] = B_aug_A[:, 8:]
B_comb[K_A:, :8] = B_aug_B[:, :8]
B_comb[K_A:, 8+P_A:] = B_aug_B[:, 8:]

c_comb = np.concatenate([c_N_A, c_N_B])

# C_comb: outputs = [C_A outputs; C_B outputs] but they have different dimensions. We can keep them separate or stack.
# Actually, for balanced truncation, we need a single C matrix that includes all outputs we care about.
# C_A has (4+3*P_A) rows, C_B has (4+3*P_B) rows.
# We can put them in block diagonal of a larger matrix:
C_comb = np.block([[C_A, np.zeros((C_A.shape[0], K_B))],
                   [np.zeros((C_B.shape[0], K_A)), C_B]])  # (4+3P_A+4+3P_B, 96)

# Compute equilibrium for zero input
# x_eq satisfies x_eq = A_comb x_eq + c_comb
# Since A_comb is stable, solve (I - A_comb) x_eq = c_comb
I = np.eye(K_A + K_B)
x_eq = np.linalg.solve(I - A_comb, c_comb)
print("x_eq computed, max abs:", np.max(np.abs(x_eq)))

# Shift the system: x_tilde = x - x_eq
# Dynamics: x_tilde_{t+1} = A_comb x_tilde_t + B_comb u_t
# Output: y_t = C_comb x_tilde_t + C_comb x_eq
# We'll apply balanced truncation to (A_comb, B_comb, C_comb) without bias.
# The bias in output will be C_comb x_eq (plus c_out later).

# Solve Lyapunov equations for Gramians
def solve_lyap_vec(A, Q):
    n = A.shape[0]
    I_n2 = np.eye(n*n)
    M = np.kron(A, A)
    vec_Q = Q.ravel()
    try:
        vec_P = np.linalg.solve(I_n2 - M, vec_Q)
    except np.linalg.LinAlgError:
        vec_P, _, _, _ = np.linalg.lstsq(I_n2 - M, vec_Q, rcond=None)
    P = vec_P.reshape(n, n)
    return (P + P.T)/2

print("Computing controllability Gramian...")
P = solve_lyap_vec(A_comb, B_comb @ B_comb.T)
print("Computing observability Gramian...")
Q = solve_lyap_vec(A_comb.T, C_comb.T @ C_comb)

# Ensure PSD
eig_P = np.linalg.eigvalsh(P)
eig_Q = np.linalg.eigvalsh(Q)
print(f"P eigenvalues: min={eig_P.min():.6e}, max={eig_P.max():.6e}")
print(f"Q eigenvalues: min={eig_Q.min():.6e}, max={eig_Q.max():.6e}")

if eig_P.min() < -1e-10:
    print("P not PSD, adjusting...")
    eig_P[eig_P < 0] = 0
if eig_Q.min() < -1e-10:
    print("Q not PSD, adjusting...")
    eig_Q[eig_Q < 0] = 0

# Compute square roots via eigen decomposition
eig_P, U_P = np.linalg.eigh(P)
eig_P[eig_P < 0] = 0
L_p = U_P @ np.diag(np.sqrt(eig_P))

eig_Q, U_Q = np.linalg.eigh(Q)
eig_Q[eig_Q < 0] = 0
L_q = U_Q @ np.diag(np.sqrt(eig_Q))

# SVD of L_q^T L_p
U, s, Vt = np.linalg.svd(L_q.T @ L_p, full_matrices=False)
print("Hankel singular values (top 20):")
print(s[:20])
print("Tail sum from order 12:", np.sum(s[12:]))

# Choose order
K_comp = 12
s_K = s[:K_comp]
U_K = U[:, :K_comp]
V_K = Vt.T[:, :K_comp]

T = L_p @ V_K @ np.diag(1/np.sqrt(s_K))
T_inv = np.diag(1/np.sqrt(s_K)) @ U_K.T @ L_q.T

A_red = T_inv @ A_comb @ T  # (K_comp, K_comp)
B_red = T_inv @ B_comb  # (K_comp, 8+P_A+P_B)
C_red = C_comb @ T  # (out_dim, K_comp)

# Check stability
eig_A_red = np.linalg.eigvals(A_red)
print(f"A_red max eigenvalue: {np.max(np.abs(eig_A_red)):.4f}")

# The reduced system output is y_t = C_red z_t + C_comb x_eq (for the shifted system).
# The bias for the n-gate of compressed units is zero because we shifted.
# Actually, the state z corresponds to T_inv x_tilde. The dynamics: z_{t+1} = A_red z_t + B_red u_t.
# In GRU, n-gate pre-activation = z_t. So we need W_hn for compressed to be A_red (compressed->compressed), B_red_P (plastic->compressed), B_red_x (input->compressed). b_ih_n = 0, b_hh_n = 0.
# But we also need to account for the equilibrium: the true non-plastic state is x = T z + x_eq.
# The output from non-plastic is V_N @ x = V_N @ T z + V_N @ x_eq.
# So V_red = V_N @ T (first 4 rows of C_A @ T for A, etc.)
# The plastic gate contributions: W_hr_PN @ x = W_hr_PN @ T z + W_hr_PN @ x_eq.
# So the constant parts are added to the plastic units' biases.

# Let's extract the reduced matrices for A and B parts.
# T has shape (96, K_comp). We split T into T_A (48, K_comp) and T_B (48, K_comp).
T_A = T[:K_A, :]  # (48, K_comp)
T_B = T[K_A:, :]  # (48, K_comp)

# Output for A: first 4 rows of C_red correspond to V_N_A @ T_A
V_out_A_red = V_N_A @ T_A  # (4, K_comp)
V_out_B_red = V_N_B @ T_B  # (4, K_comp)
V_const_A = V_N_A @ x_eq[:K_A]  # (4,)
V_const_B = V_N_B @ x_eq[K_A:]  # (4,)

# Plastic gate connections for A:
# Rows of C_A beyond 4: 4 to 4+3P_A
W_hr_PN_A = C_A[4:4+P_A, :]  # (P_A, 48)
W_hz_PN_A = C_A[4+P_A:4+2*P_A, :]
W_hn_PN_A = C_A[4+2*P_A:4+3*P_A, :]
W_hr_red_A = W_hr_PN_A @ T_A  # (P_A, K_comp)
W_hz_red_A = W_hz_PN_A @ T_A
W_hn_red_A = W_hn_PN_A @ T_A
b_hr_const_A = W_hr_PN_A @ x_eq[:K_A]
b_hz_const_A = W_hz_PN_A @ x_eq[:K_A]
b_hn_const_A = W_hn_PN_A @ x_eq[:K_A]

# Same for B
W_hr_PN_B = C_B[4:4+P_B, :]
W_hz_PN_B = C_B[4+P_B:4+2*P_B, :]
W_hn_PN_B = C_B[4+2*P_B:4+3*P_B, :]
W_hr_red_B = W_hr_PN_B @ T_B
W_hz_red_B = W_hz_PN_B @ T_B
W_hn_red_B = W_hn_PN_B @ T_B
b_hr_const_B = W_hr_PN_B @ x_eq[K_A:]
b_hz_const_B = W_hz_PN_B @ x_eq[K_A:]
b_hn_const_B = W_hn_PN_B @ x_eq[K_A:]

# B_red columns: 0:8 (x), 8:8+P_A (h_PA), 8+P_A:8+P_A+P_B (h_PB)
B_red_x = B_red[:, :8]
B_red_PA = B_red[:, 8:8+P_A]
B_red_PB = B_red[:, 8+P_A:]

# Now extract original plastic weights
def extract_plastic_weights(W_ih, W_hh, b_ih, b_hh, plastic):
    H = 64
    W_ir_P = W_ih[:H][plastic]
    W_iz_P = W_ih[H:2*H][plastic]
    W_in_P = W_ih[2*H:3*H][plastic]
    b_ir_P = b_ih[:H][plastic]
    b_iz_P = b_ih[H:2*H][plastic]
    b_in_P = b_ih[2*H:3*H][plastic]
    b_hr_P = b_hh[:H][plastic]
    b_hz_P = b_hh[H:2*H][plastic]
    b_hn_P = b_hh[2*H:3*H][plastic]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:3*H]
    W_hr_PP = W_hr[plastic][:, plastic]
    W_hz_PP = W_hz[plastic][:, plastic]
    W_hn_PP = W_hn[plastic][:, plastic]
    return (W_ir_P, W_iz_P, W_in_P, b_ir_P, b_iz_P, b_in_P, b_hr_P, b_hz_P, b_hn_P,
            W_hr_PP, W_hz_PP, W_hn_PP)

(WA_ir, WA_iz, WA_in, bA_ir, bA_iz, bA_in, bA_hr, bA_hz, bA_hn,
 WA_hr_PP, WA_hz_PP, WA_hn_PP) = extract_plastic_weights(
    arrays['A_W_ih'], arrays['A_W_hh'], arrays['A_b_ih'], arrays['A_b_hh'], plastic_A)

(WB_ir, WB_iz, WB_in, bB_ir, bB_iz, bB_in, bB_hr, bB_hz, bB_hn,
 WB_hr_PP, WB_hz_PP, WB_hn_PP) = extract_plastic_weights(
    arrays['B_W_ih'], arrays['B_W_hh'], arrays['B_b_ih'], arrays['B_b_hh'], plastic_B)

V_P_A = arrays['A_V'][:, plastic_A]
V_P_B = arrays['B_V'][:, plastic_B]
c_out_A = arrays['A_c']
c_out_B = arrays['B_c']

# Assemble GRU
H_total = 44
A_pl_start = 0
B_pl_start = P_A
Comp_start = P_A + P_B

W_ih = np.zeros((3*H_total, 8))
W_hh = np.zeros((3*H_total, H_total))
b_ih = np.zeros(3*H_total)
b_hh = np.zeros(3*H_total)
V = np.zeros((8, H_total))
c = np.zeros(8)

def assign_gate_rows(start_unit, n_units, gate, W_ih_src, W_hh_src, b_ih_src, b_hh_src):
    offset = {'r': 0, 'z': H_total, 'n': 2*H_total}[gate]
    for i in range(n_units):
        idx = start_unit + i
        W_ih[offset + idx] = W_ih_src[i]
        W_hh[offset + idx] = W_hh_src[i]
        b_ih[offset + idx] = b_ih_src[i]
        b_hh[offset + idx] = b_hh_src[i]

def build_W_hh_rows(weights_own, weights_comp, start_own, start_comp, n_own, n_comp):
    n = weights_own.shape[0]
    rows = np.zeros((n, H_total))
    rows[:, start_own:start_own+n_own] = weights_own
    if n_comp > 0:
        rows[:, start_comp:start_comp+n_comp] = weights_comp
    return rows

# A Plastic
n_A = P_A
W_hh_r_A = build_W_hh_rows(WA_hr_PP, W_hr_red_A, A_pl_start, Comp_start, n_A, K_comp)
assign_gate_rows(A_pl_start, n_A, 'r', WA_ir, W_hh_r_A, bA_ir, bA_hr + b_hr_const_A)
W_hh_z_A = build_W_hh_rows(WA_hz_PP, W_hz_red_A, A_pl_start, Comp_start, n_A, K_comp)
assign_gate_rows(A_pl_start, n_A, 'z', WA_iz, W_hh_z_A, bA_iz, bA_hz + b_hz_const_A)
W_hh_n_A = build_W_hh_rows(WA_hn_PP, W_hn_red_A, A_pl_start, Comp_start, n_A, K_comp)
assign_gate_rows(A_pl_start, n_A, 'n', WA_in, W_hh_n_A, bA_in, bA_hn + b_hn_const_A)

# B Plastic
n_B = P_B
W_hh_r_B = build_W_hh_rows(WB_hr_PP, W_hr_red_B, B_pl_start, Comp_start, n_B, K_comp)
assign_gate_rows(B_pl_start, n_B, 'r', WB_ir, W_hh_r_B, bB_ir, bB_hr + b_hr_const_B)
W_hh_z_B = build_W_hh_rows(WB_hz_PP, W_hz_red_B, B_pl_start, Comp_start, n_B, K_comp)
assign_gate_rows(B_pl_start, n_B, 'z', WB_iz, W_hh_z_B, bB_iz, bB_hz + b_hz_const_B)
W_hh_n_B = build_W_hh_rows(WB_hn_PP, W_hn_red_B, B_pl_start, Comp_start, n_B, K_comp)
assign_gate_rows(B_pl_start, n_B, 'n', WB_in, W_hh_n_B, bB_in, bB_hn + b_hn_const_B)

# Compressed
n_C = K_comp
assign_gate_rows(Comp_start, n_C, 'r', np.zeros((n_C,8)), np.zeros((n_C,H_total)),
                 np.full(n_C, 10.0), np.zeros(n_C))
assign_gate_rows(Comp_start, n_C, 'z', np.zeros((n_C,8)), np.zeros((n_C,H_total)),
                 np.full(n_C, -10.0), np.zeros(n_C))
W_hh_n_C = np.zeros((n_C, H_total))
W_hh_n_C[:, A_pl_start:A_pl_start+P_A] = B_red_PA
W_hh_n_C[:, B_pl_start:B_pl_start+P_B] = B_red_PB
W_hh_n_C[:, Comp_start:Comp_start+K_comp] = A_red
assign_gate_rows(Comp_start, n_C, 'n', B_red_x, W_hh_n_C, np.zeros(n_C), np.zeros(n_C))  # c_red = 0

# Output
V[0:4, A_pl_start:A_pl_start+P_A] = V_P_A
V[0:4, Comp_start:Comp_start+K_comp] = V_out_A_red
c[0:4] = c_out_A + V_const_A

V[4:8, B_pl_start:B_pl_start+P_B] = V_P_B
V[4:8, Comp_start:Comp_start+K_comp] = V_out_B_red
c[4:8] = c_out_B + V_const_B

# Check
for name, arr in [('W_ih', W_ih), ('W_hh', W_hh), ('b_ih', b_ih), ('b_hh', b_hh), ('V', V), ('c', c)]:
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        print(f"WARNING: {name} has NaN or inf!")

print("Max abs W_ih:", np.max(np.abs(W_ih)))
print("Max abs W_hh:", np.max(np.abs(W_hh)))
print("Max abs b_ih:", np.max(np.abs(b_ih)))
print("Max abs b_hh:", np.max(np.abs(b_hh)))
print("Max abs V:", np.max(np.abs(V)))

np.savez('/work/answer.npz', W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
print("Saved balanced truncation GRU (K=12).")
