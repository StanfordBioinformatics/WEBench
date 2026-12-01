# WHY: Compute the linearized dynamics of GRU A around zero state and zero input, using only weights.
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def linearize_gru(W_ih, W_hh, b_ih, b_hh):
    # W_ih: (192,8), W_hh: (192,64), b_ih: (192,), b_hh: (192,)
    H = 64
    W_ir = W_ih[:H]       # (64,8)
    W_iz = W_ih[H:2*H]
    W_in = W_ih[2*H:]
    W_hr = W_hh[:H]       # (64,64)
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    b_ir = b_ih[:H]
    b_iz = b_ih[H:2*H]
    b_in = b_ih[2*H:]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    b_hn = b_hh[2*H:]
    
    # Zero-state, zero-input gates
    r0 = sigmoid(b_ir + b_hr)
    z0 = sigmoid(b_iz + b_hz)
    n0 = np.tanh(b_in + r0 * b_hn)
    
    # Derivatives
    # dz/dh = z0 * (1 - z0) * W_hz  (each row scaled by z0(1-z0))
    dz_dh = (z0 * (1 - z0))[:, None] * W_hz
    dr_dh = (r0 * (1 - r0))[:, None] * W_hr
    # dn/du = 1 - n0^2
    dtanh = (1 - n0**2)
    # dn/dh = dtanh * ( (dr_dh) * b_hn + r0 * W_hn )? Actually, careful: n = tanh(u), u = W_in x + b_in + r * (W_hn h + b_hn)
    # du/dh = dr_dh * (W_hn h + b_hn) + r * W_hn. At h=0, W_hn h = 0, so du/dh = dr_dh * b_hn + r0 * W_hn.
    # dr_dh * b_hn: dr_dh is (64,64). We need to multiply each column? Actually, the term r * (W_hn h + b_hn) involves elementwise product of r and (W_hn h + b_hn). So u_i = W_in_i x + b_in_i + r_i * (W_hn_i h + b_hn_i). So du_i/dh = r_i * W_hn_i + (W_hn_i h + b_hn_i) * dr_i/dh. At h=0, du_i/dh = r_i * W_hn_i + b_hn_i * dr_i/dh. Since dr_i/dh is a row vector (1x64), b_hn_i is a scalar, so b_hn_i * dr_i/dh is a row vector.
    # So du/dh = diag(r0) @ W_hn + diag(b_hn) @ dr_dh
    du_dh = np.diag(r0) @ W_hn + np.diag(b_hn) @ dr_dh
    dn_dh = dtanh[:, None] * du_dh  # (64,64)
    
    # dh/dh_prev = - n0 * dz_dh + (1 - z0) * dn_dh + diag(z0)
    A = - n0[:, None] * dz_dh + (1 - z0)[:, None] * dn_dh + np.diag(z0)
    
    # dh/dx at 0,0:
    dz_dx = (z0 * (1 - z0))[:, None] * W_iz  # (64,8)
    dr_dx = (r0 * (1 - r0))[:, None] * W_ir
    # du/dx = W_in + diag(b_hn) @ dr_dx (since r * W_hn h term is 0)
    du_dx = W_in + np.diag(b_hn) @ dr_dx
    dn_dx = dtanh[:, None] * du_dx
    # dh/dx = - n0 * dz_dx + (1 - z0) * dn_dx
    B = - n0[:, None] * dz_dx + (1 - z0)[:, None] * dn_dx
    
    # Constant term: h_1 at x=0, h_prev=0 is (1-z0)*n0.
    # The affine linearization: h_t ≈ A h_{t-1} + B x_t + d, where d = h_1 - A*0 - B*0 = (1-z0)*n0.
    d = (1 - z0) * n0
    
    return A, B, d, r0, z0, n0

A_A, B_A, d_A, r0_A, z0_A, n0_A = linearize_gru(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, d_B, r0_B, z0_B, n0_B = linearize_gru(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

print("A_A shape:", A_A.shape)
print("Eigenvalues of A_A (magnitude max):", np.max(np.abs(np.linalg.eigvals(A_A))))
print("Eigenvalues of A_B (magnitude max):", np.max(np.abs(np.linalg.eigvals(A_B))))
print("Rank of A_A:", np.linalg.matrix_rank(A_A))
print("Rank of A_B:", np.linalg.matrix_rank(A_B))
