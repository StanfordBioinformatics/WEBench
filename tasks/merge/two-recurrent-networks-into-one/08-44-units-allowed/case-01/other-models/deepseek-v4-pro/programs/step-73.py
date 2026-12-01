# WHY: Build linearized closed-loop dynamics of the merged GRU and analyze stability and error.
import numpy as np

# Load the answer.npz (current balanced truncation GRU)
ans = np.load('/work/answer.npz')
W_ih = ans['W_ih']
W_hh = ans['W_hh']
b_ih = ans['b_ih']
b_hh = ans['b_hh']
V = ans['V']
c = ans['c']

H = 44
A_pl_start = 0
B_pl_start = 16
Comp_start = 32
P_A = 16
P_B = 16
K_comp = 12

# Extract all weight submatrices
# Plastic A r gate
W_ir_A = W_ih[0:H][A_pl_start:A_pl_start+P_A]  # (16,8)
W_hr_A = W_hh[0:H][A_pl_start:A_pl_start+P_A]  # (16,44)
b_ir_A = b_ih[0:H][A_pl_start:A_pl_start+P_A]
b_hr_A = b_hh[0:H][A_pl_start:A_pl_start+P_A]

# Plastic A z gate
W_iz_A = W_ih[H:2*H][A_pl_start:A_pl_start+P_A]
W_hz_A = W_hh[H:2*H][A_pl_start:A_pl_start+P_A]
b_iz_A = b_ih[H:2*H][A_pl_start:A_pl_start+P_A]
b_hz_A = b_hh[H:2*H][A_pl_start:A_pl_start+P_A]

# Plastic A n gate
W_in_A = W_ih[2*H:3*H][A_pl_start:A_pl_start+P_A]
W_hn_A = W_hh[2*H:3*H][A_pl_start:A_pl_start+P_A]
b_in_A = b_ih[2*H:3*H][A_pl_start:A_pl_start+P_A]
b_hn_A = b_hh[2*H:3*H][A_pl_start:A_pl_start+P_A]

# Plastic B r gate
W_ir_B = W_ih[0:H][B_pl_start:B_pl_start+P_B]
W_hr_B = W_hh[0:H][B_pl_start:B_pl_start+P_B]
b_ir_B = b_ih[0:H][B_pl_start:B_pl_start+P_B]
b_hr_B = b_hh[0:H][B_pl_start:B_pl_start+P_B]

# Plastic B z gate
W_iz_B = W_ih[H:2*H][B_pl_start:B_pl_start+P_B]
W_hz_B = W_hh[H:2*H][B_pl_start:B_pl_start+P_B]
b_iz_B = b_ih[H:2*H][B_pl_start:B_pl_start+P_B]
b_hz_B = b_hh[H:2*H][B_pl_start:B_pl_start+P_B]

# Plastic B n gate
W_in_B = W_ih[2*H:3*H][B_pl_start:B_pl_start+P_B]
W_hn_B = W_hh[2*H:3*H][B_pl_start:B_pl_start+P_B]
b_in_B = b_ih[2*H:3*H][B_pl_start:B_pl_start+P_B]
b_hn_B = b_hh[2*H:3*H][B_pl_start:B_pl_start+P_B]

# Compressed n gate
W_in_C = W_ih[2*H:3*H][Comp_start:Comp_start+K_comp]
W_hn_C = W_hh[2*H:3*H][Comp_start:Comp_start+K_comp]
b_in_C = b_ih[2*H:3*H][Comp_start:Comp_start+K_comp]
b_hn_C = b_hh[2*H:3*H][Comp_start:Comp_start+K_comp]

# Compressed r and z gates are constant (r=1, z=0)
r_C = 1.0
z_C = 0.0

# Linearization around zero state: for small h, sigmoid ~ 0.5? Actually, the operating point is not zero. The biases set the operating point. For a proper linearization, we need the equilibrium point.
# Let's compute the equilibrium point of the GRU with zero input (or mean input). But the input is not zero; it has non-zero mean. We need to find the fixed point h* such that h* = f(h*, x_mean). This is a nonlinear equation. We can approximate by assuming the non-plastic states are well approximated by the linear system's equilibrium, and the plastic states have their own equilibrium.
# Instead of full equilibrium, we can linearize around h=0 and see if the system is contractive.

# For small h, r_t ≈ sig(b_ir + b_hr) + sig'(...) * (W_ir x + W_hr h) ≈ r0 + dr. Similarly for z.
# This is messy. Better: compute the Jacobian of the GRU update at the origin (h=0, x=0) to see if it's stable. If the origin is unstable, the system may diverge.
# The update: h_t = (1-z_t) * n_t + z_t * h_{t-1}. At h=0, x=0:
# r = sig(b_ir + b_hr), z = sig(b_iz + b_hz), n = tanh(b_in + r * b_hn).
# The Jacobian w.r.t h_{t-1} is:
# J = (1-z) * diag(1 - n^2) * ( r * W_hn + diag(...) ) + diag(z) + ... 
# Actually, derivative is complicated. But we can compute it numerically.

# Let's compute the linearization around the actual operating point using the true states from pass 1.
# We have the true states h_A, h_B. We can compute the Jacobian of the GRU update at each time step and average? That's data-driven, not allowed? It's allowed because we are analyzing the weights, not fitting. We can compute the expected Jacobian using the true states (which we have from execute). This is allowed because we already have the states from pass 1.

# Let's compute the linearization of the plastic units' dynamics with respect to the compressed states.
# The plastic unit update:
# r_t = sig(W_ir x + b_ir + W_hr h_{t-1} + b_hr)
# z_t = sig(W_iz x + b_iz + W_hz h_{t-1} + b_hz)
# n_t = tanh(W_in x + b_in + r_t * (W_hn h_{t-1} + b_hn))
# h_t = (1-z_t) * n_t + z_t * h_{t-1}
# The compressed states influence the plastic units through the h_{t-1} of the compressed part (which is part of the full h_{t-1} vector).
# So the Jacobian of h_plastic_{t} w.r.t h_comp_{t-1} can be computed at the true states.

# Since we have the true h for both plastic and non-plastic, we can compute the sensitivity of plastic states to small perturbations in non-plastic states. That will tell us the loop gain.

# Let's compute the average Jacobian using the true states from pass 1.
data1 = np.load('/work/pass_1.npz')
A_state = data1['A__state']  # (8,256,64)
B_state = data1['B__state']

# We need the true non-plastic states for A and B. We have them.
plastic_A = [ 4,  9, 14, 16, 18, 19, 20, 21, 23, 24, 29, 35, 54, 59, 61, 63]
non_plastic_A = [0,1,2,3,5,6,7,8,10,11,12,13,15,17,22,25,26,27,28,30,31,32,33,34,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,55,56,57,58,60,62]
plastic_B = [3,13,21,24,25,28,31,32,34,39,42,46,50,52,58,62]
non_plastic_B = [0,1,2,4,5,6,7,8,9,10,11,12,14,15,16,17,18,19,20,22,23,26,27,29,30,33,35,36,37,38,40,41,43,44,45,47,48,49,51,53,54,55,56,57,59,60,61,63]

# For simplicity, compute the average r, z, and n for plastic units to get a linearized gain.
# The derivative of h_t w.r.t h_{t-1} for plastic unit i:
# dh_i/dh_j = (1-z_i) * dn_i/dh_j + ... + z_i * delta_ij
# dn_i/dh_j = (1 - n_i^2) * r_i * W_hn_ij  (assuming r_i is constant? Actually r_i also depends on h, but we can ignore that for small perturbations)
# So the Jacobian J_PN from non-plastic to plastic is approx: diag(1-z_P) * diag(1-n_P^2) * diag(r_P) * W_hn_PN

# Let's compute the average values from the true states.
A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)

# Load the gates from pass 2 (n) and pass 3 (r,z)
data2 = np.load('/work/pass_2.npz')
A_n = data2['A__new_gate'].reshape(-1, 64)
B_n = data2['B__new_gate'].reshape(-1, 64)
data3 = np.load('/work/pass_3.npz')
A_r = data3['A__reset_gate'].reshape(-1, 64)
A_z = data3['A__update_gate'].reshape(-1, 64)
B_r = data3['B__reset_gate'].reshape(-1, 64)
B_z = data3['B__update_gate'].reshape(-1, 64)

# For A plastic units
r_P_A = np.mean(A_r[:, plastic_A], axis=0)  # (16,)
z_P_A = np.mean(A_z[:, plastic_A], axis=0)
n_P_A = np.mean(A_n[:, plastic_A], axis=0)
# The gain from non-plastic to plastic n-gate pre-activation: r * W_hn_PN
# The derivative of n w.r.t h_N: (1-n^2) * r * W_hn_PN
# The Jacobian of h_P w.r.t h_N: diag(1-z) * diag(1-n^2) * diag(r) * W_hn_PN
# But also there is effect through r gate? We ignore.

# Compute W_hn_PN for A from the original weights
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

W_hn_A = arrays['A_W_hh'][128:192]  # (64,64)
W_hn_PN_A = W_hn_A[plastic_A][:, non_plastic_A]  # (16,48)

# Jacobian from non-plastic to A plastic
J_PN_A = np.diag(1 - z_P_A) @ np.diag(1 - n_P_A**2) @ np.diag(r_P_A) @ W_hn_PN_A
norm_J_PN_A = np.linalg.norm(J_PN_A, 2)  # spectral norm
print(f"Average norm of Jacobian from non-plastic to A plastic: {norm_J_PN_A:.4f}")

# Similarly for B
W_hn_B = arrays['B_W_hh'][128:192]
W_hn_PN_B = W_hn_B[plastic_B][:, non_plastic_B]  # (16,48)
r_P_B = np.mean(B_r[:, plastic_B], axis=0)
z_P_B = np.mean(B_z[:, plastic_B], axis=0)
n_P_B = np.mean(B_n[:, plastic_B], axis=0)
J_PN_B = np.diag(1 - z_P_B) @ np.diag(1 - n_P_B**2) @ np.diag(r_P_B) @ W_hn_PN_B
norm_J_PN_B = np.linalg.norm(J_PN_B, 2)
print(f"Average norm of Jacobian from non-plastic to B plastic: {norm_J_PN_B:.4f}")

# Now, the compressed states are z = T_inv @ (h_N - x_eq). The mapping from h_N to z has gain approx ||T_inv||.
# And the mapping from z back to h_N is T (since h_N = T z + x_eq).
# The loop gain from z to plastic to z is: B_red_P * J_PN * T? Actually, the compressed dynamics: z_{t+1} = A_red z_t + B_red_PA h_PA + B_red_PB h_PB + B_red_x x + c_red.
# The perturbation in h_P due to z is: delta_h_P = J_PN * T * delta_z.
# So the closed-loop A matrix for z is A_red + B_red_P * J_PN * T.
# But we didn't save T. However, we can compute the norm of B_red_P from the GRU weights.
# B_red_PA = W_n_hh_comp[:, A_pl_start:A_pl_start+P_A]  (12,16)
# B_red_PB = W_n_hh_comp[:, B_pl_start:B_pl_start+P_B]
B_red_PA_norm = np.linalg.norm(B_red_PA_extract, 2)
B_red_PB_norm = np.linalg.norm(B_red_PB_extract, 2)
print(f"||B_red_PA|| = {B_red_PA_norm:.4f}, ||B_red_PB|| = {B_red_PB_norm:.4f}")

# The product of norms gives an upper bound on loop gain.
# If ||B_red_P|| * ||J_PN|| * ||T|| > 1, the system may be unstable.
# We don't have T, but we can estimate its norm from the singular values of the Hankel operator.
# The balanced truncation ensures that the Hankel singular values are the singular values of the product of Gramians. The transformation T has norm related to the Gramians.
# Actually, the balanced realization has controllability and observability Gramians equal and diagonal (Hankel singular values). In that realization, the state has balanced gains. The norm of T is not directly the Hankel singular values, but the gain from u to z is bounded by sqrt(HSV). 
# This is getting too complex.

# Instead, let's directly compute the closed-loop A matrix by assembling the full linearized system using the actual GRU weights.
# We can write the update equations for the combined state vector [h_PA, h_PB, h_comp] linearized around zero (or mean). Since the biases are not zero, we should linearize around the equilibrium. Let's find the equilibrium by solving the fixed-point equations with zero input (or mean input).
# But we can just compute the Jacobian at the origin to check stability. If it's unstable at origin, it may be stable at the actual operating point? Possibly, but if the origin is unstable, perturbations will grow until nonlinearities limit them, causing large errors.

# Compute the Jacobian of the full GRU update at h=0, x=0.
def sigmoid(x):
    return 1/(1+np.exp(-x))

def gru_jacobian_at_zero(W_ih, W_hh, b_ih, b_hh):
    H = W_ih.shape[0] // 3
    # h=0, x=0
    r = sigmoid(b_ih[:H] + b_hh[:H])  # (H,)
    z = sigmoid(b_ih[H:2*H] + b_hh[H:2*H])  # (H,)
    n = np.tanh(b_ih[2*H:3*H] + r * b_hh[2*H:3*H])  # (H,)
    # Derivatives:
    # n_t = tanh(W_in x + b_in + r * (W_hn h + b_hn))
    # At h=0, x=0: n = tanh(b_in + r * b_hn)
    # dn/dh = (1 - n^2) * r * W_hn
    # Also r and z depend on h? For non-plastic units, W_ir and W_iz are zero, so r and z don't depend on h. For plastic units, they do. We'll include those derivatives.
    # r = sig(W_ir x + b_ir + W_hr h + b_hr)
    # dr/dh = r(1-r) * W_hr
    # z = sig(...) -> dz/dh = z(1-z) * W_hz
    # h_t = (1-z) * n + z * h_{t-1}
    # dh_t/dh_{t-1} = diag(z) + (1-z)*dn/dh + diag(n)*dz/dh? Actually, derivative of (1-z)*n w.r.t h:
    # d/dh ((1-z)n) = -n * dz/dh + (1-z) * dn/dh
    # So J = diag(z) - diag(n) @ diag(z(1-z)) @ W_hz + diag(1-z) @ diag(1-n^2) @ (diag(r) @ W_hn + diag(W_hn @ 0? wait, n also depends on r which depends on h. So:
    # dn/dh = (1-n^2) * (r * W_hn + diag(W_hn h + b_hn) @ dr/dh)  but at h=0, the second term is diag(b_hn) @ dr/dh.
    # dr/dh = diag(r(1-r)) @ W_hr
    # So dn/dh = (1-n^2) * (r * W_hn + diag(b_hn) @ diag(r(1-r)) @ W_hr)
    # This is full Jacobian.
    # Let's compute it using automatic differentiation? We can do it numerically with finite differences.
    # Since we only have numpy, we can compute the Jacobian by perturbing each state dimension.
    # Actually, we can compute analytically using the above formulas.
    H = W_ih.shape[0] // 3
    r0 = sigmoid(b_ih[:H] + b_hh[:H])
    z0 = sigmoid(b_ih[H:2*H] + b_hh[H:2*H])
    n0 = np.tanh(b_ih[2*H:3*H] + r0 * b_hh[2*H:3*H])
    
    # Derivative of n w.r.t h at 0:
    # term1: (1-n0^2) * diag(r0) @ W_hn
    # term2: (1-n0^2) * diag(b_hn) @ diag(r0*(1-r0)) @ W_hr
    dn_dh = np.diag(1 - n0**2) @ (np.diag(r0) @ W_hh[2*H:3*H] + np.diag(b_hh[2*H:3*H]) @ np.diag(r0*(1-r0)) @ W_hh[:H])
    
    # Derivative of z w.r.t h: diag(z0*(1-z0)) @ W_hz
    dz_dh = np.diag(z0*(1-z0)) @ W_hh[H:2*H]
    
    # Jacobian
    J = np.diag(z0) - np.diag(n0) @ dz_dh + np.diag(1 - z0) @ dn_dh
    return J, r0, z0, n0

print("\nComputing Jacobian of the merged GRU at origin...")
J, r0, z0, n0 = gru_jacobian_at_zero(W_ih, W_hh, b_ih, b_hh)
eig_J = np.linalg.eigvals(J)
max_abs_eig = np.max(np.abs(eig_J))
print(f"Max absolute eigenvalue of J at origin: {max_abs_eig:.6f}")
if max_abs_eig < 1:
    print("The origin is locally stable.")
else:
    print("The origin is unstable! Eigenvalues > 1 in magnitude will cause divergence.")
    large_eig = eig_J[np.abs(eig_J) > 1]
    print(f"Number of unstable eigenvalues: {len(large_eig)}")
    print(f"Unstable eigenvalues (magnitudes): {np.abs(large_eig)}")

# Check the compressed unit part of the Jacobian
print("\nEigenvalues of compressed-to-compressed block (A_red):")
A_red_block = J[Comp_start:Comp_start+K_comp, Comp_start:Comp_start+K_comp]
eig_A_red = np.linalg.eigvals(A_red_block)
print(f"Max abs: {np.max(np.abs(eig_A_red)):.6f}")
