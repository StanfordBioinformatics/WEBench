# WHY: Compute observability rank for linearized GRUs around fixed points.
import numpy as np

A_W_ih = W['A_W_ih']
A_W_hh = W['A_W_hh']
A_b_ih = W['A_b_ih']
A_b_hh = W['A_b_hh']
A_V = W['A_V']

B_W_ih = W['B_W_ih']
B_W_hh = W['B_W_hh']
B_b_ih = W['B_b_ih']
B_b_hh = W['B_b_hh']
B_V = W['B_V']

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, max_iter=5000, tol=1e-12):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    for i in range(max_iter):
        r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
        z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
        n = np.tanh(W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:]))
        h_new = (1 - z) * n + z * h
        diff = np.linalg.norm(h_new - h)
        if diff < tol:
            break
        h = h_new
    return h

def linearize_A_matrix(hstar, W_ih, W_hh, b_ih, b_hh):
    H = hstar.shape[0]
    x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ hstar + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ hstar + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ hstar + b_hh[2*H:])
    n = np.tanh(u)
    dr = r * (1 - r)
    dz = z * (1 - z)
    dn = 1 - n**2
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_hn = b_hh[2*H:]
    dr_dh = dr[:, None] * W_hr
    dz_dh = dz[:, None] * W_hz
    du_dh = r[:, None] * W_hn + (W_hn @ hstar + b_hn)[:, None] * dr_dh
    dn_dh = dn[:, None] * du_dh
    A = - n[:, None] * dz_dh + (1 - z)[:, None] * dn_dh + np.diag(z)
    return A

hstar_A = find_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
hstar_B = find_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)

A_A = linearize_A_matrix(hstar_A, A_W_ih, A_W_hh, A_b_ih, A_b_hh)
A_B = linearize_A_matrix(hstar_B, B_W_ih, B_W_hh, B_b_ih, B_b_hh)

# Observability matrix
def obs_rank(A, C, tol=1e-8):
    n = A.shape[0]
    O = C.copy()
    rank = np.linalg.matrix_rank(O, tol=tol)
    for k in range(1, n):
        O = np.vstack([O, O[-C.shape[0]:] @ A])
        new_rank = np.linalg.matrix_rank(O, tol=tol)
        if new_rank == rank:
            break
        rank = new_rank
    return rank

print("Observability rank A:", obs_rank(A_A, A_V))
print("Observability rank B:", obs_rank(A_B, B_V))
