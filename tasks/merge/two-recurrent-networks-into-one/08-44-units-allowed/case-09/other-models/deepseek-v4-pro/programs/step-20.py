# WHY: Build Candidate 1: select top 22 units from A and B by output contribution (norm(V)*state_std) from pass 1, assemble merged GRU.
import numpy as np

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

# Load pass 1 state to compute importance
data = np.load('/work/pass_1.npz')
A_state = data['A__state']  # (4,256,64)
B_state = data['B__state']
A_state_flat = A_state.reshape(-1, 64)
B_state_flat = B_state.reshape(-1, 64)
A_std = A_state_flat.std(axis=0)
B_std = B_state_flat.std(axis=0)
A_out_contrib = np.linalg.norm(A_V, axis=0) * A_std
B_out_contrib = np.linalg.norm(B_V, axis=0) * B_std

A_order = np.argsort(A_out_contrib)[::-1]
B_order = np.argsort(B_out_contrib)[::-1]
A_sel = A_order[:22]
B_sel = B_order[:22]
print("A selected indices:", A_sel)
print("B selected indices:", B_sel)

H_new = 44
H_A = 22
H_B = 22

# Initialize new weight arrays
W_ih_new = np.zeros((3*H_new, 8))
W_hh_new = np.zeros((3*H_new, H_new))
b_ih_new = np.zeros(3*H_new)
b_hh_new = np.zeros(3*H_new)
V_new = np.zeros((8, H_new))
c_new = np.zeros(8)

# For each gate: r=0..H-1, z=H..2H-1, n=2H..3H-1
gate_names = ['r', 'z', 'n']
for g_idx, gate in enumerate(gate_names):
    # Row slices in source arrays
    src_start = g_idx * 64
    src_end = (g_idx + 1) * 64
    # Row slices in new arrays
    new_start = g_idx * H_new
    new_end = (g_idx + 1) * H_new
    
    # A part
    for i_new, i_src in enumerate(A_sel):
        new_row = new_start + i_new
        # W_ih
        W_ih_new[new_row, :] = A_W_ih[src_start + i_src, :]
        # b_ih
        b_ih_new[new_row] = A_b_ih[src_start + i_src]
        # b_hh
        b_hh_new[new_row] = A_b_hh[src_start + i_src]
        # W_hh: only connections from A units
        for j_new, j_src in enumerate(A_sel):
            W_hh_new[new_row, j_new] = A_W_hh[src_start + i_src, j_src]
    
    # B part
    for i_new, i_src in enumerate(B_sel):
        new_row = new_start + H_A + i_new
        W_ih_new[new_row, :] = B_W_ih[src_start + i_src, :]
        b_ih_new[new_row] = B_b_ih[src_start + i_src]
        b_hh_new[new_row] = B_b_hh[src_start + i_src]
        for j_new, j_src in enumerate(B_sel):
            W_hh_new[new_row, H_A + j_new] = B_W_hh[src_start + i_src, j_src]

# V matrix
V_new[:4, :H_A] = A_V[:, A_sel]
V_new[4:, H_A:] = B_V[:, B_sel]

# c vector
c_new[:4] = A_c
c_new[4:] = B_c

# Save candidate
np.savez('/work/answer.npz',
         W_ih=W_ih_new,
         W_hh=W_hh_new,
         b_ih=b_ih_new,
         b_hh=b_hh_new,
         V=V_new,
         c=c_new)
print("Candidate 1 saved. Shapes:")
print("W_ih:", W_ih_new.shape)
print("W_hh:", W_hh_new.shape)
print("b_ih:", b_ih_new.shape)
print("b_hh:", b_hh_new.shape)
print("V:", V_new.shape)
print("c:", c_new.shape)
