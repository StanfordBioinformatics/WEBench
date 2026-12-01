# WHY: Compute the linearized system around the fixed point for A and B, perform balanced truncation, and obtain projection matrices.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, sqrtm

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def linearize_gru(W_ih, W_hh, b_ih, b_hh, V, c):
    H = W_ih.shape[0] // 3
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    W_in = W_ih[2*H:]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_in = b_ih[2*H:]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    b_hn = b_hh[2*H:]
    
    # Find fixed point h for x=0
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        diff = np.linalg.norm(h_new - h)
        h = h_new
        if diff < 1e-12:
            break
    # Compute gates at fixed point
    r_fp = sigmoid(b_ir + W_hr @ h + b_hr)
    z_fp = sigmoid(b_iz + W_hz @ h + b_hz)
    n_fp = tanh(b_in + r_fp * (W_hn @ h + b_hn))
    
    # Compute Jacobian dF/dh at (h, x=0)
    # F(h) = (1-z) * n + z * h
    # z = sigmoid(pre_z), r = sigmoid(pre_r), n = tanh(pre_n)
    # pre_z = W_iz x + b_iz + W_hz h + b_hz
    # pre_r = W_ir x + b_ir + W_hr h + b_hr
    # pre_n = W_in x + b_in + r * (W_hn h + b_hn)
    # 
    # Derivatives:
    # dz/dh = z*(1-z) * W_hz   (row vector for each unit)
    # dr/dh = r*(1-r) * W_hr
    # dn/dh = (1 - n^2) * [ r * W_hn + (W_hn h + b_hn) * dr/dh ]? Wait, careful.
    # Actually, pre_n = W_in x + b_in + r * (W_hn h + b_hn)
    # So d(pre_n)/dh = r * W_hn + (W_hn h + b_hn) * dr/dh (where dr/dh is a matrix)
    # Then dn/dh = (1 - n^2) * d(pre_n)/dh (elementwise multiply (1-n^2) with each row of d(pre_n)/dh? Actually n is a vector, and (1-n^2) is a vector. The derivative dn_i/dh_j = (1 - n_i^2) * d(pre_n_i)/dh_j.
    # So d(pre_n)/dh is a matrix (H,H). Then dn/dh = diag(1 - n^2) @ d(pre_n)/dh.
    # 
    # And dF/dh = diag(1 - z) @ dn/dh + diag(n) @ (-dz/dh) + diag(z) + diag(h) @ dz/dh? Wait, F = (1-z)*n + z*h
    # dF/dh = diag(1-z) @ dn/dh + diag(n) @ (-dz/dh) + diag(z) + diag(h) @ dz/dh? No, elementwise product.
    # For each component i: F_i = (1 - z_i) n_i + z_i h_i
    # dF_i/dh_j = (1 - z_i) dn_i/dh_j - n_i dz_i/dh_j + delta_{ij} z_i + h_i dz_i/dh_j
    # So matrix form: dF/dh = diag(1-z) @ dn/dh - diag(n) @ dz/dh + diag(z) + diag(h) @ dz/dh
    # = diag(1-z) @ dn/dh + (diag(h) - diag(n)) @ dz/dh + diag(z)
    
    # Compute the matrices numerically for simplicity
    eps = 1e-6
    A = np.zeros((H, H))  # dF/dh
    B = np.zeros((H, 8))  # dF/dx
    # For x=0
    x0 = np.zeros(8)
    for j in range(H):
        h_plus = h.copy(); h_plus[j] += eps
        r_p = sigmoid(b_ir + W_ir @ x0 + b_ir*0 + W_hr @ h_plus + b_hr)  # careful: b_ir already added? Actually pre_r = W_ir x + b_ir + W_hr h + b_hr
        # Wait, the equation: r_t = sig(W_ir x_t + b_ir + W_hr h_{t-1} + b_hr). So pre_r = W_ir x + b_ir + W_hr h + b_hr.
        # In code above I used b_ir + W_hr @ h + b_hr? Let's correct.
        pre_r_p = W_ir @ x0 + b_ir + W_hr @ h_plus + b_hr
        pre_z_p = W_iz @ x0 + b_iz + W_hz @ h_plus + b_hz
        r_p = sigmoid(pre_r_p)
        z_p = sigmoid(pre_z_p)
        pre_n_p = W_in @ x0 + b_in + r_p * (W_hn @ h_plus + b_hn)
        n_p = tanh(pre_n_p)
        F_p = (1 - z_p) * n_p + z_p * h_plus
        
        h_minus = h.copy(); h_minus[j] -= eps
        pre_r_m = W_ir @ x0 + b_ir + W_hr @ h_minus + b_hr
        pre_z_m = W_iz @ x0 + b_iz + W_hz @ h_minus + b_hz
        r_m = sigmoid(pre_r_m)
        z_m = sigmoid(pre_z_m)
        pre_n_m = W_in @ x0 + b_in + r_m * (W_hn @ h_minus + b_hn)
        n_m = tanh(pre_n_m)
        F_m = (1 - z_m) * n_m + z_m * h_minus
        
        A[:, j] = (F_p - F_m) / (2*eps)
    
    for j in range(8):
        x_plus = x0.copy(); x_plus[j] = eps
        pre_r_p = W_ir @ x_plus + b_ir + W_hr @ h + b_hr
        pre_z_p = W_iz @ x_plus + b_iz + W_hz @ h + b_hz
        r_p = sigmoid(pre_r_p)
        z_p = sigmoid(pre_z_p)
        pre_n_p = W_in @ x_plus + b_in + r_p * (W_hn @ h + b_hn)
        n_p = tanh(pre_n_p)
        F_p = (1 - z_p) * n_p + z_p * h
        
        x_minus = x0.copy(); x_minus[j] = -eps
        pre_r_m = W_ir @ x_minus + b_ir + W_hr @ h + b_hr
        pre_z_m = W_iz @ x_minus + b_iz + W_hz @ h + b_hz
        r_m = sigmoid(pre_r_m)
        z_m = sigmoid(pre_z_m)
        pre_n_m = W_in @ x_minus + b_in + r_m * (W_hn @ h + b_hn)
        n_m = tanh(pre_n_m)
        F_m = (1 - z_m) * n_m + z_m * h
        
        B[:, j] = (F_p - F_m) / (2*eps)
    
    C = V  # (4, H)
    D = c  # (4,)  - not used in dynamics
    
    return A, B, C, D, h

src = np.load('/work/_public.npz')
A_A, B_A, C_A, D_A, h_A = linearize_gru(src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'], src['A_V'], src['A_c'])
A_B, B_B, C_B, D_B, h_B = linearize_gru(src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'], src['B_V'], src['B_c'])

print("A eigenvalues max abs:", np.max(np.abs(np.linalg.eigvals(A_A))))
print("B eigenvalues max abs:", np.max(np.abs(np.linalg.eigvals(A_B))))

# Compute controllability and observability Gramians
def compute_gramians(A, B, C):
    # Solve discrete Lyapunov: W_c = A W_c A^T + B B^T
    W_c = solve_discrete_lyapunov(A, B @ B.T)
    # W_o = A^T W_o A + C^T C
    W_o = solve_discrete_lyapunov(A.T, C.T @ C)
    # Ensure symmetry and positive semi-definiteness
    W_c = (W_c + W_c.T) / 2
    W_o = (W_o + W_o.T) / 2
    # Hankel singular values: sqrt(eig(W_c @ W_o))
    # Use eigh for symmetric matrices? W_c @ W_o is not symmetric. We can compute the square root of the eigenvalues of W_c @ W_o.
    # Better: compute the Cholesky factors and SVD.
    # But for now, just compute eigenvalues of product and take sqrt of absolute values, then sort.
    prod = W_c @ W_o
    eigvals = np.linalg.eigvals(prod)
    # They should be real and non-negative in theory, but numerical errors may produce small imaginary parts.
    hsv = np.sqrt(np.abs(eigvals))
    # Sort descending
    idx = np.argsort(-hsv)
    return W_c, W_o, hsv[idx]

W_cA, W_oA, hsvA = compute_gramians(A_A, B_A, C_A)
W_cB, W_oB, hsvB = compute_gramians(A_B, B_B, C_B)

print("A Hankel singular values (top 20):", hsvA[:20])
print("B Hankel singular values (top 20):", hsvB[:20])
print("A number of HSV > 1e-8:", np.sum(hsvA > 1e-8))
print("B number of HSV > 1e-8:", np.sum(hsvB > 1e-8))

# For balanced truncation, we need to find transformation matrices.
# Standard algorithm:
# 1. Compute Cholesky factors: W_c = L_c L_c^T, W_o = L_o L_o^T
# 2. SVD of L_o^T L_c = U S V^T
# 3. Truncation: T = L_c V S^{-1/2} (for the first K columns), and T^{-1} = S^{-1/2} U^T L_o^T
# But we can just use the 'balanced' basis from the square root of the Gramians.
# Actually, we can use the function `scipy.linalg`? Not available? We have scipy.
# Let's implement balanced truncation.

def balanced_truncation(A, B, C, K):
    H = A.shape[0]
    # Solve Lyapunov
    W_c = solve_discrete_lyapunov(A, B @ B.T)
    W_o = solve_discrete_lyapunov(A.T, C.T @ C)
    W_c = (W_c + W_c.T) / 2
    W_o = (W_o + W_o.T) / 2
    # Cholesky
    try:
        L_c = np.linalg.cholesky(W_c)
    except np.linalg.LinAlgError:
        # Add small regularization
        L_c = np.linalg.cholesky(W_c + np.eye(H)*1e-10)
    try:
        L_o = np.linalg.cholesky(W_o)
    except np.linalg.LinAlgError:
        L_o = np.linalg.cholesky(W_o + np.eye(H)*1e-10)
    # SVD of L_o^T @ L_c
    U, S, Vt = np.linalg.svd(L_o.T @ L_c, full_matrices=False)
    # S is in descending order
    # Transformation: T = L_c @ Vt.T @ diag(1/sqrt(S))  (but careful with dimensions)
    # Actually, standard balanced truncation:
    # T = L_c V S^{-1/2}  (for the first K columns)
    # T_inv = S^{-1/2} U^T L_o^T
    S_sqrt_inv = np.diag(1.0 / np.sqrt(S[:K]))
    T = L_c @ Vt.T[:, :K] @ S_sqrt_inv  # (H, K)
    T_inv = S_sqrt_inv @ U[:, :K].T @ L_o.T  # (K, H)
    
    # Reduced system
    A_red = T_inv @ A @ T
    B_red = T_inv @ B
    C_red = C @ T
    return A_red, B_red, C_red, T, T_inv

# Test for A with K=22
A_redA, B_redA, C_redA, T_A, T_inv_A = balanced_truncation(A_A, B_A, C_A, 22)
A_redB, B_redB, C_redB, T_B, T_inv_B = balanced_truncation(A_B, B_B, C_B, 22)
print("Reduced A shapes: A:", A_redA.shape, "B:", B_redA.shape, "C:", C_redA.shape)
print("Reduced B shapes: A:", A_redB.shape, "B:", B_redB.shape, "C:", C_redB.shape)

# Check eigenvalues of reduced A
eigA_red = np.linalg.eigvals(A_redA)
eigB_red = np.linalg.eigvals(A_redB)
print("Max abs eig reduced A:", np.max(np.abs(eigA_red)))
print("Max abs eig reduced B:", np.max(np.abs(eigB_red)))

# Now we need to use the projection matrices T and T_inv to project the full GRU equations.
# The full GRU state h (64,) can be approximated as h ≈ T @ z, where z is the reduced state (K,).
# The reduced dynamics: z_{t+1} = T_inv @ F( T @ z_t, x_t ) where F is the GRU update.
# But F is nonlinear. We can compute the reduced GRU by projecting the weight matrices:
# For each gate, we have W_hr (64,64). The contribution to the gate pre-activation is W_hr @ h ≈ W_hr @ T @ z.
# So we can define reduced gate matrices: W_hr_red = T_inv @ W_hr @ T? No, careful.
# The gate pre-activation for the full system: pre_r = W_ir x + b_ir + W_hr h + b_hr.
# In the reduced space, we want the same pre-activation? Actually, the gate values are computed elementwise for each unit. We can't easily project the gate because it's nonlinear and each unit has its own gate. The standard approach for nonlinear model reduction is to evaluate the nonlinearity in the full space and then project, but that defeats the purpose (we still need to compute all 64 units). Instead, we can approximate the nonlinearity by assuming the gates are functions of the reduced state. Since the gate pre-activations are linear in h, we can project the weight matrices:
# Let z be the reduced state (K,). The approximate full state is h = T z.
# Then pre_r ≈ W_ir x + b_ir + W_hr T z + b_hr.
# But this pre_r is a 64-dim vector. The gate r is sigmoid(pre_r). That's still 64-dim. We need to compute r for all 64 units, then multiply by W_hn etc. So we still need to simulate 64 units. That doesn't reduce computation.
# 
# A different approach: we can project the GRU equations by using a Petrov-Galerkin projection: multiply the state update equation by T_inv from the left, assuming the residual is orthogonal to the test space.
# The state update is h_t = F(h_{t-1}, x_t). We approximate h_t ≈ T z_t.
# The residual is T z_t - F(T z_{t-1}, x_t). We enforce T_inv @ residual = 0:
# z_t = T_inv @ F(T z_{t-1}, x_t).
# This gives a reduced-order model with K state variables. To compute F(T z, x), we must evaluate the full 64-dim GRU equations, then project the result. That still uses 64 units internally but outputs K units. However, we can implement this as a new GRU with K units if we approximate the nonlinearity further. But we can also just implement the projected GRU directly: the new GRU will have K units, and its weight matrices will be defined by projecting the original weights. Specifically:
# - Input weights: W_ir_new = T_inv @ W_ir  (K,8)
# - Recurrent weights: W_hr_new = T_inv @ W_hr @ T  (K,K)
# - Biases: b_ir_new = T_inv @ b_ir, b_hr_new = T_inv @ b_hr
# - Similarly for z and n.
# - Output weights: V_new = V @ T  (4,K)
# - Output bias: c_new = c + V @ (I - T @ T_inv) @ h_mean? Actually, we need bias correction.
# 
# This is exactly what I did with PCA but using the balanced truncation basis instead of PCA basis. The difference is the choice of T and T_inv.
# For PCA, we used T = U_K (64, K) and T_inv = T^T (since U_K is orthonormal). But for balanced truncation, T_inv is a different matrix (not just transpose).
# 
# So let's build a reduced GRU using the balanced truncation projection matrices T and T_inv.

def project_gru(W_ih, W_hh, b_ih, b_hh, V, c, T, T_inv):
    H_orig = W_ih.shape[0] // 3
    K = T.shape[1]
    
    W_ih_new = np.zeros((3*K, 8))
    W_hh_new = np.zeros((3*K, K))
    b_ih_new = np.zeros(3*K)
    b_hh_new = np.zeros(3*K)
    
    for gate, row_offset in [('r', 0), ('z', H_orig), ('n', 2*H_orig)]:
        if gate == 'r':
            dst_rows = np.arange(K)
        elif gate == 'z':
            dst_rows = np.arange(K, 2*K)
        else:
            dst_rows = np.arange(2*K, 3*K)
        
        W_ih_gate = W_ih[row_offset:row_offset+H_orig]  # (H_orig,8)
        W_hh_gate = W_hh[row_offset:row_offset+H_orig]  # (H_orig,H_orig)
        b_ih_gate = b_ih[row_offset:row_offset+H_orig]
        b_hh_gate = b_hh[row_offset:row_offset+H_orig]
        
        W_ih_new[dst_rows] = T_inv @ W_ih_gate
        W_hh_new[dst_rows] = T_inv @ W_hh_gate @ T
        b_ih_new[dst_rows] = T_inv @ b_ih_gate
        b_hh_new[dst_rows] = T_inv @ b_hh_gate
    
    V_new = V @ T  # (4, K)
    # Bias correction: the full output is y = V h + c. With h ≈ T z, y ≈ V T z + c.
    # But if we initialize z_0 = 0, then h_0 = T z_0 = 0, which matches full system h_0=0. So no correction needed for initial state.
    # However, the projection introduces error because T_inv @ T = I, but T @ T_inv != I. The full state h is approximated by T z, but the true state has components orthogonal to T. Those components contribute to the output. We can add a constant correction to c to account for the mean of the orthogonal part.
    # But since we don't have data, we can estimate the mean from the fixed point? The fixed point h_fp satisfies F(h_fp,0)=h_fp. In the reduced system, the fixed point z_fp should satisfy z_fp = T_inv @ F(T z_fp, 0). The output at fixed point is V h_fp + c. The reduced output is V T z_fp + c_new. We want them to match at the fixed point at least.
    # So we can set c_new = c + V (h_fp - T z_fp), where z_fp is the fixed point of the reduced system.
    # We can compute z_fp by iterating the reduced GRU.
    # Let's compute that.
    return W_ih_new, W_hh_new, b_ih_new, b_hh_new, V_new, c, T_inv, T

# But we need to compute the fixed point of the reduced GRU to correct c. We'll do that later.

# For now, let's just create reduced models for A and B with K=22 using balanced truncation basis.
K = 22
T_A, T_inv_A = balanced_truncation(A_A, B_A, C_A, K)[3:5]  # returns T, T_inv
T_B, T_inv_B = balanced_truncation(A_B, B_B, C_B, K)[3:5]

print("T_A shape:", T_A.shape, "T_inv_A shape:", T_inv_A.shape)

# Project A
W_ih_A_red, W_hh_A_red, b_ih_A_red, b_hh_A_red, V_A_red, c_A_red, _, _ = project_gru(
    src['A_W_ih'], src['A_W_hh'], src['A_b_ih'], src['A_b_hh'], src['A_V'], src['A_c'], T_A, T_inv_A)

# Project B
W_ih_B_red, W_hh_B_red, b_ih_B_red, b_hh_B_red, V_B_red, c_B_red, _, _ = project_gru(
    src['B_W_ih'], src['B_W_hh'], src['B_b_ih'], src['B_b_hh'], src['B_V'], src['B_c'], T_B, T_inv_B)

# Merge into 44-unit GRU
H_new = 44
W_ih_merge = np.zeros((3*H_new, 8))
W_hh_merge = np.zeros((3*H_new, H_new))
b_ih_merge = np.zeros(3*H_new)
b_hh_merge = np.zeros(3*H_new)
V_merge = np.zeros((8, H_new))
c_merge = np.zeros(8)

# Fill A part (units 0..21)
Ka = 22
Kb = 22
for gate, offset_dst, offset_src in [('r', 0, 0), ('z', H_new, Ka), ('n', 2*H_new, 2*Ka)]:
    # A: src rows 0..Ka-1, dst rows offset_dst..offset_dst+Ka-1
    W_ih_merge[offset_dst:offset_dst+Ka] = W_ih_A_red[offset_src:offset_src+Ka]
    W_hh_merge[offset_dst:offset_dst+Ka, :Ka] = W_hh_A_red[offset_src:offset_src+Ka, :]
    b_ih_merge[offset_dst:offset_dst+Ka] = b_ih_A_red[offset_src:offset_src+Ka]
    b_hh_merge[offset_dst:offset_dst+Ka] = b_hh_A_red[offset_src:offset_src+Ka]

for gate, offset_dst, offset_src in [('r', Ka, 0), ('z', H_new+Ka, Kb), ('n', 2*H_new+Ka, 2*Kb)]:
    W_ih_merge[offset_dst:offset_dst+Kb] = W_ih_B_red[offset_src:offset_src+Kb]
    W_hh_merge[offset_dst:offset_dst+Kb, Ka:Ka+Kb] = W_hh_B_red[offset_src:offset_src+Kb, :]
    b_ih_merge[offset_dst:offset_dst+Kb] = b_ih_B_red[offset_src:offset_src+Kb]
    b_hh_merge[offset_dst:offset_dst+Kb] = b_hh_B_red[offset_src:offset_src+Kb]

V_merge[:4, :Ka] = V_A_red
V_merge[4:, Ka:Ka+Kb] = V_B_red
c_merge[:4] = c_A_red
c_merge[4:] = c_B_red

# Save merged
np.savez('/work/answer.npz', W_ih=W_ih_merge, W_hh=W_hh_merge, b_ih=b_ih_merge, b_hh=b_hh_merge, V=V_merge, c=c_merge)
print("Saved merged balanced-truncation GRU")
