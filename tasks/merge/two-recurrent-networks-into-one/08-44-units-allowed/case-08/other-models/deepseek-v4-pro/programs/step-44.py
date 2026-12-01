# WHY: Build candidate using uncentered PCA on combined states from 16 sequences, with correct initial condition mapping.
import numpy as np

# Load recorded states from pass1 and pass4
pass1 = np.load('/work/pass_1.npz')
pass4 = np.load('/work/pass_4.npz')
A_state1 = pass1['A__state']  # (8,256,64)
B_state1 = pass1['B__state']
A_state4 = pass4['A__state']
B_state4 = pass4['B__state']

# Concatenate
A_state = np.concatenate([A_state1, A_state4], axis=0)  # (16,256,64)
B_state = np.concatenate([B_state1, B_state4], axis=0)

n, T, _ = A_state.shape

# Build combined state matrix: concatenate A and B along last axis -> (n, T, 128)
h_comb = np.concatenate([A_state, B_state], axis=2)  # (16,256,128)
h_flat = h_comb.reshape(-1, 128)  # (N, 128)

# SVD of uncentered data
U, S, Vt = np.linalg.svd(h_flat, full_matrices=False)
# Vt shape (128, min(N,128)) but N > 128, so Vt is (128,128)
print("Singular values top 10:", S[:10])
print("Total variance (sum of squares):", np.sum(S**2))

# Take top K=44
K = 44
Q = Vt[:K, :].T  # (128, 44)
P = Q.T  # (44, 128)

# Build combined GRU weights (128 units)
H_comb = 128
H_src = 64

src = np.load('/work/_public.npz')
A_W_ih = src['A_W_ih']; A_W_hh = src['A_W_hh']; A_b_ih = src['A_b_ih']; A_b_hh = src['A_b_hh']; A_V = src['A_V']; A_c = src['A_c']
B_W_ih = src['B_W_ih']; B_W_hh = src['B_W_hh']; B_b_ih = src['B_b_ih']; B_b_hh = src['B_b_hh']; B_V = src['B_V']; B_c = src['B_c']

# Build combined weight matrices
W_ih_comb = np.zeros((3*H_comb, 8))
W_hh_comb = np.zeros((3*H_comb, H_comb))
b_ih_comb = np.zeros(3*H_comb)
b_hh_comb = np.zeros(3*H_comb)
V_comb = np.zeros((8, H_comb))
c_comb = np.zeros(8)

for gate, offset_src, offset_dst in [('r', 0, 0), ('z', H_src, H_comb), ('n', 2*H_src, 2*H_comb)]:
    # A part: rows offset_src:offset_src+H_src, columns 0:H_src
    W_ih_comb[offset_dst:offset_dst+H_src, :] = A_W_ih[offset_src:offset_src+H_src]
    W_hh_comb[offset_dst:offset_dst+H_src, :H_src] = A_W_hh[offset_src:offset_src+H_src, :]
    b_ih_comb[offset_dst:offset_dst+H_src] = A_b_ih[offset_src:offset_src+H_src]
    b_hh_comb[offset_dst:offset_dst+H_src] = A_b_hh[offset_src:offset_src+H_src]
    # B part: rows offset_src:offset_src+H_src, columns H_src:2*H_src
    W_ih_comb[offset_dst+H_src:offset_dst+2*H_src, :] = B_W_ih[offset_src:offset_src+H_src]
    W_hh_comb[offset_dst+H_src:offset_dst+2*H_src, H_src:2*H_src] = B_W_hh[offset_src:offset_src+H_src, :]
    b_ih_comb[offset_dst+H_src:offset_dst+2*H_src] = B_b_ih[offset_src:offset_src+H_src]
    b_hh_comb[offset_dst+H_src:offset_dst+2*H_src] = B_b_hh[offset_src:offset_src+H_src]

V_comb[:4, :H_src] = A_V
V_comb[4:, H_src:2*H_src] = B_V
c_comb[:4] = A_c
c_comb[4:] = B_c

# Project to K units
W_ih_new = np.zeros((3*K, 8))
W_hh_new = np.zeros((3*K, K))
b_ih_new = np.zeros(3*K)
b_hh_new = np.zeros(3*K)
V_new = np.zeros((8, K))
c_new = c_comb.copy()

for gate, offset_src, offset_dst in [('r', 0, 0), ('z', H_comb, K), ('n', 2*H_comb, 2*K)]:
    W_ih_gate = W_ih_comb[offset_src:offset_src+H_comb]  # (128, 8)
    W_hh_gate = W_hh_comb[offset_src:offset_src+H_comb]  # (128, 128)
    b_ih_gate = b_ih_comb[offset_src:offset_src+H_comb]
    b_hh_gate = b_hh_comb[offset_src:offset_src+H_comb]
    
    W_ih_new[offset_dst:offset_dst+K] = P @ W_ih_gate
    W_hh_new[offset_dst:offset_dst+K] = P @ W_hh_gate @ Q
    b_ih_new[offset_dst:offset_dst+K] = P @ b_ih_gate
    b_hh_new[offset_dst:offset_dst+K] = P @ b_hh_gate

V_new = V_comb @ Q

# Save
np.savez('/work/answer.npz', W_ih=W_ih_new, W_hh=W_hh_new, b_ih=b_ih_new, b_hh=b_hh_new, V=V_new, c=c_new)
print("Saved PCA-uncentered merged GRU")
