# WHY: Combine state data from all passes (20 sequences) to fit better affine maps, build reduced GRUs with 23 A units and 21 B units, and enforce stability.
import numpy as np
from numpy.linalg import lstsq

# Load all state data
pass1 = np.load('/work/pass_1.npz')
A_state_1 = pass1['A__state']  # (4,256,64)
B_state_1 = pass1['B__state']

pass12 = np.load('/work/pass_12.npz')
A_state_12 = pass12['A__state']  # (16,256,64)

pass13 = np.load('/work/pass_13.npz')
B_state_13 = pass13['B__state']  # (16,256,64)

# Concatenate
A_state = np.concatenate([A_state_1, A_state_12], axis=0)  # (20,256,64)
B_state = np.concatenate([B_state_1, B_state_13], axis=0)  # (20,256,64)
print("A state shape:", A_state.shape)
print("B state shape:", B_state.shape)

A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)

# Source weights
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']; A_V = W['A_V']; A_c = W['A_c']
B_W_ih = W['B_W_ih']; B_W_hh = W['B_W_hh']; B_b_ih = W['B_b_ih']; B_b_hh = W['B_b_hh']; B_V = W['B_V']; B_c = W['B_c']

# Compute output contribution ranking from state data
A_std = A_state_flat.std(axis=0)
B_std = B_state_flat.std(axis=0)
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std
rank_A = np.argsort(A_out_contrib)[::-1]
rank_B = np.argsort(B_out_contrib)[::-1]

# Allocate 23 to A, 21 to B
rA = 23
rB = 21
A_kept = rank_A[:rA]
B_kept = rank_B[:rB]
A_rem = np.setdiff1d(np.arange(64), A_kept)
B_rem = np.setdiff1d(np.arange(64), B_kept)

# Fit affine maps from kept states only
def fit_affine(X, Y):
    X_aug = np.hstack([X, np.ones((X.shape[0], 1))])
    coeff, _, _, _ = lstsq(X_aug, Y)
    P = coeff[:-1, :].T
    q = coeff[-1, :]
    return P, q

P_A, q_A = fit_affine(A_state_flat[:, A_kept], A_state_flat[:, A_rem])
P_B, q_B = fit_affine(B_state_flat[:, B_kept], B_state_flat[:, B_rem])

def build_reduced(W_ih, W_hh, b_ih, b_hh, V, c, kept, removed, P, q, scale=1.0):
    H = W_hh.shape[1]; K = len(kept)
    new_W_ih = np.zeros((3*K, 8)); new_W_hh = np.zeros((3*K, K))
    new_b_ih = np.zeros(3*K); new_b_hh = np.zeros(3*K)
    for g in range(3):
        start = g*H; end = (g+1)*H
        W_ih_g = W_ih[start:end]; W_hh_g = W_hh[start:end]; b_ih_g = b_ih[start:end]; b_hh_g = b_hh[start:end]
        new_W_ih[g*K:(g+1)*K, :] = W_ih_g[kept, :]
        new_b_ih[g*K:(g+1)*K] = b_ih_g[kept]
        W_hh_KK = W_hh_g[kept][:, kept]; W_hh_KR = W_hh_g[kept][:, removed]
        new_W_hh[g*K:(g+1)*K, :] = (W_hh_KK + W_hh_KR @ P) * scale
        new_b_hh[g*K:(g+1)*K] = b_hh_g[kept] + W_hh_KR @ q
    V_new = V[:, kept] + V[:, removed] @ P
    c_new = c + V[:, removed] @ q
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh, V_new, c_new

# First try without scaling
A_red = build_reduced(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_rem, P_A, q_A)
B_red = build_reduced(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept, B_rem, P_B, q_B)

# Check spectral radius of reduced A and B at zero state
def sigmoid(x): return 1/(1+np.exp(-x))
def spectral_radius_zero(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]; h=np.zeros(H); x=np.zeros(8)
    r = sigmoid(W_ih[:H]@x + b_ih[:H] + W_hh[:H]@h + b_hh[:H])
    z = sigmoid(W_ih[H:2*H]@x + b_ih[H:2*H] + W_hh[H:2*H]@h + b_hh[H:2*H])
    u = W_ih[2*H:]@x + b_ih[2*H:] + r*(W_hh[2*H:]@h + b_hh[2*H:])
    n = np.tanh(u)
    dr=r*(1-r); dz=z*(1-z); dn=1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]; b_hn=b_hh[2*H:]
    dr_dh=dr[:,None]*W_hr; dz_dh=dz[:,None]*W_hz
    du_dh=r[:,None]*W_hn + (W_hn@h+b_hn)[:,None]*dr_dh
    dn_dh=dn[:,None]*du_dh
    A = -n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    return max(abs(np.linalg.eigvals(A)))

srA = spectral_radius_zero(A_red[0], A_red[1], A_red[2], A_red[3])
srB = spectral_radius_zero(B_red[0], B_red[1], B_red[2], B_red[3])
print(f"Spectral radius: A={srA:.4f}, B={srB:.4f}")

# If > 1.05, scale down W_hh
scaleA = 1.0
scaleB = 1.0
if srA > 1.05:
    scaleA = 0.95 / srA
    print(f"Scaling A by {scaleA}")
if srB > 1.05:
    scaleB = 0.95 / srB
    print(f"Scaling B by {scaleB}")

if scaleA != 1.0 or scaleB != 1.0:
    A_red = build_reduced(A_W_ih, A_W_hh, A_b_ih, A_b_hh, A_V, A_c, A_kept, A_rem, P_A, q_A, scaleA)
    B_red = build_reduced(B_W_ih, B_W_hh, B_b_ih, B_b_hh, B_V, B_c, B_kept, B_rem, P_B, q_B, scaleB)

# Merge
H_new = rA + rB
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

for g in range(3):
    W_ih_new[g*H_new:g*H_new+rA, :] = A_red[0][g*rA:(g+1)*rA, :]
    b_ih_new[g*H_new:g*H_new+rA] = A_red[2][g*rA:(g+1)*rA]
    b_hh_new[g*H_new:g*H_new+rA] = A_red[3][g*rA:(g+1)*rA]
    W_hh_new[g*H_new:g*H_new+rA, :rA] = A_red[1][g*rA:(g+1)*rA, :]
    
    W_ih_new[g*H_new+rA:g*H_new+H_new, :] = B_red[0][g*rB:(g+1)*rB, :]
    b_ih_new[g*H_new+rA:g*H_new+H_new] = B_red[2][g*rB:(g+1)*rB]
    b_hh_new[g*H_new+rA:g*H_new+H_new] = B_red[3][g*rB:(g+1)*rB]
    W_hh_new[g*H_new+rA:g*H_new+H_new, rA:] = B_red[1][g*rB:(g+1)*rB, :]

V_new[:4, :rA] = A_red[4]
V_new[4:, rA:] = B_red[4]
c_new[:4] = A_red[5]
c_new[4:] = B_red[5]

np.savez('/work/answer.npz',
         W_ih=W_ih_new, W_hh=W_hh_new,
         b_ih=b_ih_new, b_hh=b_hh_new,
         V=V_new, c=c_new)
print("Saved candidate with 23+21 units, scaled.")
