# WHY: Fix the build_reduced_gru function and rebuild candidate 3.
import numpy as np
from numpy.linalg import lstsq

data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (4,256,64)
B_state = data['B__state']

A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']
A_c = W['A_c']

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']
B_c = W['B_c']

def fit_affine(state_flat, kept_idx, removed_idx):
    X = state_flat[:, kept_idx]
    Y = state_flat[:, removed_idx]
    X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
    coeff, _, _, _ = lstsq(X_aug, Y)
    P = coeff[:-1, :].T  # (R, K)
    q = coeff[-1, :]      # (R,)
    return P, q

def build_reduced_gru(W_ih, W_hh, b_ih, b_hh, V, c, kept_idx, removed_idx, P, q):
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
        b_ih_g = b_ih[start:end]     # (H,)
        b_hh_g = b_hh[start:end]     # (H,)
        
        # Input weights: keep rows for kept units
        new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :]
        new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
        
        # Recurrent: W_hh_new = W_hh_g[kept, kept] + W_hh_g[kept, removed] @ P
        W_hh_KK = W_hh_g[kept][:, kept]
        W_hh_KR = W_hh_g[kept][:, removed]
        new_W_hh[g*K:(g+1)*K, :] = W_hh_KK + W_hh_KR @ P
        
        # b_hh_new = b_hh_g[kept] + W_hh_KR @ q
        new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
    
    V_new = V[:, kept] + V[:, removed] @ P
    c_new = c + V[:, removed] @ q
    
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# Compute importances
A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)
A_std = A_state_flat.std(axis=0)
B_std = B_state_flat.std(axis=0)
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std
A_order = np.argsort(A_out_contrib)[::-1]
B_order = np.argsort(B_out_contrib)[::-1]

A_kept = A_order[:22]
B_kept = B_order[:22]
A_removed = np.setdiff1d(np.arange(64), A_kept)
B_removed = np.setdiff1d(np.arange(64), B_kept)

P_A, q_A = fit_affine(A_state_flat, A_kept, A_removed)
P_B, q_B = fit_affine(B_state_flat, B_kept, B_removed)

A_red = build_reduced_gru(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_removed, P_A, q_A)
B_red = build_reduced_gru(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept, B_removed, P_B, q_B)

# Merge
H_new = 44
K_A = 22
K_B = 22
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    # A part
    W_ih_new[g*H_new : g*H_new + K_A, :] = A_red[0][g*K_A:(g+1)*K_A, :]
    b_ih_new[g*H_new : g*H_new + K_A] = A_red[2][g*K_A:(g+1)*K_A]
    b_hh_new[g*H_new : g*H_new + K_A] = A_red[3][g*K_A:(g+1)*K_A]
    W_hh_new[g*H_new : g*H_new + K_A, :K_A] = A_red[1][g*K_A:(g+1)*K_A, :]
    # B part
    W_ih_new[g*H_new + K_A : g*H_new + H_new, :] = B_red[0][g*K_B:(g+1)*K_B, :]
    b_ih_new[g*H_new + K_A : g*H_new + H_new] = B_red[2][g*K_B:(g+1)*K_B]
    b_hh_new[g*H_new + K_A : g*H_new + H_new] = B_red[3][g*K_B:(g+1)*K_B]
    W_hh_new[g*H_new + K_A : g*H_new + H_new, K_A:] = B_red[1][g*K_B:(g+1)*K_B, :]

V_new[:4, :K_A] = A_red[4]
V_new[4:, K_A:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

np.savez('/work/answer.npz',
         W_ih=W_ih_new,
         W_hh=W_hh_new,
         b_ih=b_ih_new,
         b_hh=b_hh_new,
         V=V_new,
         c=c_new)
print("Candidate 3 saved.")
print("Norms: W_ih", np.linalg.norm(W_ih_new), "W_hh", np.linalg.norm(W_hh_new))
