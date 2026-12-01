# WHY: Find fixed point of each GRU for zero input by iterative simulation (fixed-point iteration).
import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def gru_step(x, h_prev, W_ih, W_hh, b_ih, b_hh):
    H = h_prev.shape[0]
    # r
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h_prev + b_hh[:H])
    # z
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h_prev + b_hh[H:2*H])
    # n
    n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h_prev + b_hh[2*H:]))
    h = (1 - z) * n + z * h_prev
    return h

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=10000, tol=1e-12):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    for i in range(max_iter):
        h_new = gru_step(x, h, W_ih, W_hh, b_ih, b_hh)
        diff = np.linalg.norm(h_new - h)
        if diff < tol:
            print(f"Converged in {i+1} iterations, diff={diff}")
            return h_new
        h = h_new
    print(f"Not converged, diff={diff}")
    return h

hstar_A = find_fixed_point(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
hstar_B = find_fixed_point(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])
print("h* A norm:", np.linalg.norm(hstar_A), "mean:", hstar_A.mean())
print("h* B norm:", np.linalg.norm(hstar_B), "mean:", hstar_B.mean())

# Now linearize around h* and x=0
def linearize_at(hstar, W_ih, W_hh, b_ih, b_hh):
    H = hstar.shape[0]
    x = np.zeros(8)
    # compute gates at h*
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    # pre-n
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    
    # Derivatives
    dr = r * (1 - r)
    dz = z * (1 - z)
    dn = 1 - n**2
    
    W_ir = W_ih[:H]
    W_iz = W_ih[H:2*H]
    W_in = W_ih[2*H:]
    W_hr = W_hh[:H]
    W_hz = W_hh[H:2*H]
    W_hn = W_hh[2*H:]
    b_hr = b_hh[:H]
    b_hz = b_hh[H:2*H]
    b_hn = b_hh[2*H:]
    
    # Jacobian of h w.r.t. h_prev
    # dr/dh_prev = dr[:,None] * W_hr
    dr_dh = dr[:, None] * W_hr
    dz_dh = dz[:, None] * W_hz
    # du/dh_prev = r * W_hn + (W_hn @ hstar + b_hn)[:, None] * dr_dh
    du_dh = r[:, None] * W_hn + (W_hn @ hstar + b_hn)[:, None] * dr_dh
    dn_dh = dn[:, None] * du_dh
    # dh/dh_prev = - n[:,None] * dz_dh + (1-z)[:,None] * dn_dh + diag(z)
    A = - n[:, None] * dz_dh + (1 - z)[:, None] * dn_dh + np.diag(z)
    
    # Jacobian w.r.t x
    dr_dx = dr[:, None] * W_ir
    dz_dx = dz[:, None] * W_iz
    du_dx = W_in + (W_hn @ hstar + b_hn)[:, None] * dr_dx
    dn_dx = dn[:, None] * du_dx
    B = - n[:, None] * dz_dx + (1 - z)[:, None] * dn_dx
    
    # Constant term d = h_next - A @ hstar - B @ x
    h_next = gru_step(x, hstar, W_ih, W_hh, b_ih, b_hh)
    d = h_next - A @ hstar  # since x=0
    return A, B, d, r, z, n

A_A, B_A, d_A, r_A, z_A, n_A = linearize_at(hstar_A, W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, d_B, r_B, z_B, n_B = linearize_at(hstar_B, W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

print("Spectral radius A_A:", max(abs(np.linalg.eigvals(A_A))))
print("Spectral radius A_B:", max(abs(np.linalg.eigvals(A_B))))
