# WHY: Analyze the closed-loop dynamics by computing bounds on the compressed unit pre-activations and checking the feedback loop.
import numpy as np

# Load the saved answer.npz from the last attempt (pass 8) to analyze its weights.
data = np.load('/work/answer.npz')
W_ih = data['W_ih']
W_hh = data['W_hh']
b_ih = data['b_ih']
b_hh = data['b_hh']
V = data['V']
c = data['c']

H = 44
# Extract compressed units' n-gate weights
# Layout: A plastic 0..14, B plastic 15..29, Compressed 30..43
A_pl_start = 0
B_pl_start = 15
Comp_start = 30
K_comp = 14
P_A = 15
P_B = 15

# n-gate for compressed units
W_n_ih = W_ih[2*H:3*H][Comp_start:Comp_start+K_comp]  # (14, 8)
W_n_hh = W_hh[2*H:3*H][Comp_start:Comp_start+K_comp]  # (14, 44)
b_n_ih = b_ih[2*H:2*H+H][Comp_start:Comp_start+K_comp]  # wait, offset is 2*H? Actually indices: 0..H-1 r, H..2H-1 z, 2H..3H-1 n.
b_n_ih = b_ih[2*H:3*H][Comp_start:Comp_start+K_comp]  # (14,)
b_n_hh = b_hh[2*H:3*H][Comp_start:Comp_start+K_comp]  # (14,)

# Compute max absolute pre-activation bound
# pre = W_n_ih @ x + b_n_ih + W_n_hh @ h + b_n_hh
# |pre| <= sum(|W_n_ih|) * max|x| + |b_n_ih| + sum(|W_n_hh|) * max|h| + |b_n_hh|
# max|x| = 1, max|h| = 1
abs_W_ih_sum = np.sum(np.abs(W_n_ih), axis=1)  # (14,)
abs_W_hh_sum = np.sum(np.abs(W_n_hh), axis=1)  # (14,)
max_pre = abs_W_ih_sum + np.abs(b_n_ih) + abs_W_hh_sum + np.abs(b_n_hh)
print("Max possible pre-activation for compressed units (worst-case bound):")
print(f"  min: {max_pre.min():.4f}, max: {max_pre.max():.4f}, mean: {max_pre.mean():.4f}")

# Also compute the linear dynamics matrices we embedded
# The n-gate weights for compressed units are:
# W_n_ih = B_red_x
# W_n_hh has columns: A_pl_start..A_pl_start+P_A = B_red_PA, B_pl_start..B_pl_start+P_B = B_red_PB, Comp_start..Comp_start+K_comp = A_red
# b_n_ih = c_red
# b_n_hh = 0

B_red_x = W_n_ih  # (14,8)
B_red_PA = W_n_hh[:, A_pl_start:A_pl_start+P_A]  # (14,15)
B_red_PB = W_n_hh[:, B_pl_start:B_pl_start+P_B]  # (14,15)
A_red = W_n_hh[:, Comp_start:Comp_start+K_comp]  # (14,14)
c_red = b_n_ih

# Compute eigenvalues of A_red
eig_A = np.linalg.eigvals(A_red)
print(f"\nA_red max eigenvalue: {np.max(np.abs(eig_A)):.6f}")
# Check if stable
if np.max(np.abs(eig_A)) < 1:
    print("A_red is stable.")
else:
    print("A_red is unstable!")

# Compute the norm of the feedback matrix from plastic to compressed and back
# Plastic to compressed: B_red_P = [B_red_PA, B_red_PB]  (14, 30)
# Compressed to plastic: the plastic units' n-gate has W_hn_red for compressed part.
# Let's extract the compressed-to-plastic weights for A plastic units.
W_n_hh_A_pl = W_hh[2*H:3*H][A_pl_start:A_pl_start+P_A]  # (15, 44)
W_hn_red_A = W_n_hh_A_pl[:, Comp_start:Comp_start+K_comp]  # (15, 14)

W_n_hh_B_pl = W_hh[2*H:3*H][B_pl_start:B_pl_start+P_B]  # (15, 44)
W_hn_red_B = W_n_hh_B_pl[:, Comp_start:Comp_start+K_comp]  # (15, 14)

# Spectral norm of the loop gain? Approximate using Frobenius norms.
norm_B_red = np.linalg.norm(np.hstack([B_red_PA, B_red_PB]))  # 2-norm (largest singular value)
norm_W_hn_A = np.linalg.norm(W_hn_red_A)
norm_W_hn_B = np.linalg.norm(W_hn_red_B)
print(f"\nFeedback norms:")
print(f"  ||B_red_P|| (plastic->compressed): {norm_B_red:.4f}")
print(f"  ||W_hn_red_A|| (compressed->A plastic): {norm_W_hn_A:.4f}")
print(f"  ||W_hn_red_B|| (compressed->B plastic): {norm_W_hn_B:.4f}")

# The plastic dynamics also involve r and z gates which scale the effect. But roughly, loop gain ~ ||B_red_P|| * ||W_hn_red||.
# If this product is > 1, errors can be amplified.

# Let's also compute the pre-activation bound using actual typical values from pass 1
# We can't run the GRU, but we can use the true plastic states from pass 1 to compute what the compressed pre-activation would be in open-loop.
# That we already did and it was small. The difference in closed-loop is that plastic states are not the true ones.
# Let's see how much the plastic states would change if the compressed states are perturbed.

# The plastic unit n-gate pre-activation is:
# pre_n_i = W_in_i x + b_in_i + r_i * (W_hn_i h + b_hn_i)
# The change in pre_n due to change in h (from compressed) is: r_i * W_hn_i (delta_h)
# The r_i is in [0,1]. So the maximum gain from compressed to plastic n-gate is bounded by |W_hn_red|.
# The plastic state change then propagates back to compressed via B_red_P.
# The loop gain from compressed to compressed via one plastic step is: B_red_P * diag(r_i) * W_hn_red (for A) plus similar for B.
# This is a linear approximation.

# We can compute the overall closed-loop system matrix for the combined linearized system.
# Let's build the linearized dynamics of the plastic units around zero state? Actually, we can linearize around the operating point.
# But perhaps the issue is simply that the plastic states are not accurate because the compressed states are not perfectly reproducing the non-plastic states.
# The open-loop error E=0.03 means the compressed states approximate the non-plastic states well, but the plastic units are sensitive to those inputs.
# Let's check the sensitivity: For each plastic unit, the input from non-plastic is W_hn_PN @ h^N. If we replace h^N with its approximation, the error in this input is W_hn_PN @ (h^N - h^N_approx).
# The variance of this error can be computed from the open-loop residual.
# We can compute the open-loop residual variance and multiply by the plastic unit sensitivity to estimate closed-loop error.

# Let's compute the residual of non-plastic states in the open-loop simulation (using true plastic states).
# We have the true non-plastic states from pass 1 and the linear approximation from our earlier open-loop simulation.
# We can compute the error in h^N.
