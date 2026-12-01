# WHY: Compute linearized system outputs for A and B around fixed points on the test inputs, and compare to true outputs.
import numpy as np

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
    
    dr = r * (1 - r)
    dz = z * (1 - z)
    dn = 1 - n**2
    
    W_ir = W_ih[:H]; W_iz = W_ih[H:2*H]; W_in = W_ih[2*H:]
    W_hr = W_hh[:H]; W_hz = W_hh[H:2*H]; W_hn = W_hh[2*H:]
    b_hr = b_hh[:H]; b_hz = b_hh[H:2*H]; b_hn = b_hh[2*H:]
    
    dr_dh = dr[:, None] * W_hr
    dz_dh = dz[:, None] * W_hz
    du_dh = r[:, None] * W_hn + (W_hn @ hstar + b_hn)[:, None] * dr_dh
    dn_dh = dn[:, None] * du_dh
    
    A = - n[:, None] * dz_dh + (1 - z)[:, None] * dn_dh + np.diag(z)
    
    dr_dx = dr[:, None] * W_ir
    dz_dx = dz[:, None] * W_iz
    du_dx = W_in + (W_hn @ hstar + b_hn)[:, None] * dr_dx
    dn_dx = dn[:, None] * du_dx
    B = - n[:, None] * dz_dx + (1 - z)[:, None] * dn_dx
    
    # d = h_next - A @ hstar - B @ x
    h_next = np.tanh(W_in @ x + b_ih[2*H:] + r * (W_hn @ hstar + b_hn))  # n at fixed point
    h_next = (1 - z) * h_next + z * hstar  # h at next step if x=0 and h_prev=hstar
    d = h_next - A @ hstar
    
    return A, B, d, hstar

A_A, B_A, d_A, hstar_A = linearize_at_fixed_point(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, d_B, hstar_B = linearize_at_fixed_point(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

print("A_A spectral radius:", max(abs(np.linalg.eigvals(A_A))))
print("B_A spectral radius:", max(abs(np.linalg.eigvals(A_B))))

# Simulate linear system on the 4 test inputs
inputs = np.load('/work/inputs_4.npy')  # (4,256,8)
n_seq, T, _ = inputs.shape

def simulate_linear(A, B, d, hstar, V, c, inputs):
    n_seq, T, _ = inputs.shape
    H = A.shape[0]
    k = V.shape[0]
    h = np.zeros((n_seq, H))
    # initial state: we should use hstar? Actually, the linearization is around hstar, so the state deviation δh = h - hstar follows δh_{t} = A δh_{t-1} + B x_t + d.
    # But d = h_next - A hstar (at x=0). For zero input, the fixed point is hstar. So the full state h_t = hstar + δh_t.
    # We'll simulate δh starting from δh_0 = -hstar (since h_0 = 0 => δh_0 = -hstar).
    delta_h = -hstar  # initial deviation
    outputs = np.zeros((n_seq, T, k))
    for t in range(T):
        x = inputs[:, t, :]
        # delta_h_next = A @ delta_h + B @ x + d
        # But careful: d was computed as h_next - A @ hstar at x=0. For nonzero x, the linearization is:
        # h_{t+1} ≈ hstar + A (h_t - hstar) + B x_t.
        # So delta_h_{t+1} = A delta_h_t + B x_t.
        # Wait, let's derive properly:
        # Linearization around (hstar, 0): 
        # h_{t+1} = f(h_t, x_t) ≈ f(hstar, 0) + ∂f/∂h (h_t - hstar) + ∂f/∂x x_t
        # f(hstar, 0) = hstar (by definition of fixed point? Actually, we computed hstar as the fixed point for x=0, so f(hstar,0)=hstar.)
        # So h_{t+1} ≈ hstar + A (h_t - hstar) + B x_t.
        # Let δ_t = h_t - hstar. Then δ_{t+1} ≈ A δ_t + B x_t.
        # With δ_0 = -hstar.
        # So the simulation:
        delta_h = A @ delta_h + B @ x.T  # delta_h is (n_seq, H); need to handle batch matmul
        # Actually, we need per-sequence. We'll loop over batch.
        pass
