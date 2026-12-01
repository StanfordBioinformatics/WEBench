# WHY: Build candidate using affine compensation from kept units and input to removed units, with kept units selected by LOO importance.
import numpy as np
from numpy.linalg import lstsq

# Load pass 1 data
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (4,256,64)
B_state = data['B__state']
inputs = np.load('/work/inputs_4.npy')  # (4,256,8)

# Flatten
n_seq, T, _ = A_state.shape
A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)
inputs_flat = inputs.reshape(-1, 8)

# Source weights
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

# Compute LOO importances (or use linear covariance ranking)
# Let's use linear covariance ranking computed earlier (from linearized system + input covariance)
# We already computed rank_A and rank_B based on linear covariance. Let's recompute quickly.
def sigmoid(x):
    return 1/(1+np.exp(-x))

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=10000, tol=1e-14):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    for i in range(max_iter):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        if np.linalg.norm(h_new - h) < tol:
            break
        h = h_new
    return h

def linearize_at_fixed_point(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]
    hstar = find_fixed_point(W_ih, W_hh, b_ih, b_hh)
    x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    dr = r*(1-r); dz = z*(1-z); dn = 1 - n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]
    b_hn=b_hh[2*H:]
    dr_dh = dr[:,None]*W_hr
    dz_dh = dz[:,None]*W_hz
    du_dh = r[:,None]*W_hn + (W_hn@hstar + b_hn)[:,None]*dr_dh
    dn_dh = dn[:,None]*du_dh
    A = - n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    dr_dx = dr[:,None]*W_ir
    dz_dx = dz[:,None]*W_iz
    du_dx = W_in + (W_hn@hstar + b_hn)[:,None]*dr_dx
    dn_dx = dn[:,None]*du_dx
    B = - n[:,None]*dz_dx + (1-z)[:,None]*dn_dx
    return A, B, hstar

from scipy.linalg import solve_discrete_lyapunov

# Input covariance
Sigma_x = np.diag([0.33854167, 0.33854167, 0.33854167, 0.14973958, 0.14973958, 0.14973958, 0.04677083, 0.03507812])
Sigma_x[6,7] = 0.01169271
Sigma_x[7,6] = 0.01169271

A_A, B_A, _ = linearize_at_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
P_A = solve_discrete_lyapunov(A_A, B_A @ Sigma_x @ B_A.T)
var_A = np.diag(P_A)
out_contrib_A = np.linalg.norm(A_V, axis=0)**2 * var_A
rank_A = np.argsort(out_contrib_A)[::-1]

A_B, B_B, _ = linearize_at_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)
P_B = solve_discrete_lyapunov(A_B, B_B @ Sigma_x @ B_B.T)
var_B = np.diag(P_B)
out_contrib_B = np.linalg.norm(B_V, axis=0)**2 * var_B
rank_B = np.argsort(out_contrib_B)[::-1]

# Choose kept units: top 22 by linear covariance
A_kept = rank_A[:22]
B_kept = rank_B[:22]
A_removed = np.setdiff1d(np.arange(64), A_kept)
B_removed = np.setdiff1d(np.arange(64), B_kept)
print("A kept:", A_kept)
print("B kept:", B_kept)

# Fit affine map from (h_kept, x) to h_removed
def fit_affine_with_input(state_flat, inputs_flat, kept_idx, removed_idx):
    X = np.hstack([state_flat[:, kept_idx], inputs_flat])  # (N, K + 8)
    Y = state_flat[:, removed_idx]  # (N, R)
    X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
    coeff, _, _, _ = lstsq(X_aug, Y)
    P = coeff[:len(kept_idx), :].T  # (R, K)
    Q = coeff[len(kept_idx):len(kept_idx)+8, :].T  # (R, 8)
    q = coeff[-1, :]  # (R,)
    return P, Q, q

P_A, Q_A, q_A = fit_affine_with_input(A_state_flat, inputs_flat, A_kept, A_removed)
P_B, Q_B, q_B = fit_affine_with_input(B_state_flat, inputs_flat, B_kept, B_removed)

# Build reduced GRU with compensation
def build_reduced_gru_with_input(W_ih, W_hh, b_ih, b_hh, V, c, kept_idx, removed_idx, P, Q, q):
    H = W_hh.shape[1]
    K = len(kept_idx)
    kept = kept_idx
    removed = removed_idx
    
    new_W_ih = np.zeros((3*K, 8))
    new_W_hh = np.zeros((3*K, K))
    new_b_ih = np.zeros(3*K)
    new_b_hh = np.zeros(3*K)
    
    for g in range(3):
        start = g * H
        end = (g + 1) * H
        W_ih_g = W_ih[start:end, :]  # (H,8)
        W_hh_g = W_hh[start:end, :]  # (H,H)
        b_ih_g = b_ih[start:end]
        b_hh_g = b_hh[start:end]
        
        # Input weights: original + compensation from removed units' dependence on input
        # new_W_ih = W_ih_g[kept, :] + W_hh_g[kept, removed] @ Q
        new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :] + W_hh_g[kept][:, removed] @ Q
        new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
        
        # Recurrent weights: W_hh_KK + W_hh_KR @ P
        W_hh_KK = W_hh_g[kept][:, kept]
        W_hh_KR = W_hh_g[kept][:, removed]
        new_W_hh[g*K:(g+1)*K, :] = W_hh_KK + W_hh_KR @ P
        
        # b_hh compensation: b_hh_g[kept] + W_hh_KR @ q
        new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
    
    V_new = V[:, kept] + V[:, removed] @ P
    c_new = c + V[:, removed] @ q
    # Also need to add V[:, removed] @ Q to something? No, Q maps input to removed state; its effect on output is through V_removed * h_removed.
    # But in our reduced GRU, we don't have the removed units; their contribution to output is already accounted via the modified V and c? Wait:
    # y = V_K h_K + V_R h_R + c
    #   = V_K h_K + V_R (P h_K + Q x + q) + c
    #   = (V_K + V_R P) h_K + (V_R Q) x + (c + V_R q)
    # The term (V_R Q) x depends on the current input x. In our reduced GRU, the output is computed as V_new h_new + c_new, where h_new is the reduced state. There is no direct input term in the output equation. So we cannot capture V_R Q x unless we add it to the output. But the GRU output equation is y = V h + c, with no direct input. So we cannot exactly compensate for the input-dependent part of the removed units in the output. However, we could modify the reduced state dynamics to account for this by adding the input term into the state update, and then rely on the state to carry that information to the output. But that would be a different compensation.
    # Actually, the term V_R Q x is a direct feedthrough from input to output. The original GRU does not have feedthrough; all influence of input on output goes through the state. In our reduced model, if we drop units, we lose that feedthrough. To compensate, we could augment the reduced state with the input? Not possible without changing architecture.
    # So using input in the affine map for state reconstruction is not fully realizable in the output unless we absorb it into the state dynamics. But we can modify the recurrent weights and biases to make the kept state approximate the effect of the input on the removed state over time. The Q x term can be integrated into the state update by treating it as an additional input to the kept units: the input affects the kept units' pre-activations directly via the modified W_ih (we did that) and also through the removed units' recurrent connections. But the output layer still lacks the direct V_R Q x term. However, if the removed units' states are slow to respond to input, the direct term might be small. We'll check the norm of V_R Q. If it's significant, we might need to adjust c? No, c is constant, can't depend on x.
    # We can't add direct input to output in a GRU. So maybe including x in the state affine map is not helpful for output; it's better to only use h_K to predict h_R. The input's direct effect on output is already captured by the kept units' dynamics. The removed units' states also depend on input, but that dependence is mediated by the recurrent dynamics; the part of h_R that is explained by x given h_K is the "new" information from input that hasn't yet been integrated into h_K. Over time, that information will be captured by h_K. Since we care about outputs at every step, the instantaneous direct effect might matter. But we cannot replicate direct feedthrough. So we should not use Q in the output compensation (since we can't add V_R Q x). We'll just use P and q for state compensation, and for W_ih we'll keep the original W_ih for kept units (no Q addition). However, we can still add Q to W_ih because that changes how input affects the kept units, which might help the kept state better mimic the full state's response. But the output layer still misses V_R Q x. Let's estimate the magnitude of V_R Q.
    # We'll compute and decide.
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# First, let's see the norm of V_R Q for A and B
V_R_A = A_V[:, A_removed]  # (4, R)
V_R_B = B_V[:, B_removed]
print("Norm of V_R @ Q for A:", np.linalg.norm(V_R_A @ Q_A))
print("Norm of V_R @ P for A:", np.linalg.norm(V_R_A @ P_A))
print("Norm of V_R for A:", np.linalg.norm(V_R_A))
# If V_R Q is small compared to V_R, the direct feedthrough is small.
# Let's also compute the output error if we drop the Q x term.
