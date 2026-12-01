# WHY: Simulate linearized GRU and compare outputs to true outputs from pass 1.
import numpy as np

data = np.load('/work/pass_1.npz')
A_true_out = data['A__outputs']
B_true_out = data['B__outputs']
inputs = np.load('/work/inputs_4.npy')

def sigmoid(x):
    return 1/(1+np.exp(-x))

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
    dr = r*(1-r); dz = z*(1-z); dn = 1-n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]
    b_hr=b_hh[:H]; b_hz=b_hh[H:2*H]; b_hn=b_hh[2*H:]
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
    # d not needed for delta form
    return A, B, hstar

A_A, B_A, hstar_A = linearize_at_fixed_point(W['A_W_ih'], W['A_W_hh'], W['A_b_ih'], W['A_b_hh'])
A_B, B_B, hstar_B = linearize_at_fixed_point(W['B_W_ih'], W['B_W_hh'], W['B_b_ih'], W['B_b_hh'])

# Simulate linearized system
def simulate_linear(A, B, hstar, V, c, inputs):
    n_seq, T, _ = inputs.shape
    H = A.shape[0]
    k = V.shape[0]
    delta = np.zeros((n_seq, H))
    delta[:] = -hstar  # initial delta
    outputs = np.zeros((n_seq, T, k))
    for t in range(T):
        x = inputs[:, t, :]  # (n_seq, 8)
        # delta_{t+1} = A delta_t + B x_t
        delta = (A @ delta.T).T + (B @ x.T).T  # (n_seq, H)
        h_t = hstar + delta
        outputs[:, t, :] = (V @ h_t.T).T + c
    return outputs

A_V = W['A_V']; A_c = W['A_c']
B_V = W['B_V']; B_c = W['B_c']

A_lin_out = simulate_linear(A_A, B_A, hstar_A, A_V, A_c, inputs)
B_lin_out = simulate_linear(A_B, B_B, hstar_B, B_V, B_c, inputs)

def norm_error(y_true, y_hat):
    ybar = y_true.mean(axis=(0,1), keepdims=True)
    num = np.sum((y_hat - y_true)**2)
    den = np.sum((y_true - ybar)**2)
    return np.sqrt(num/den)

print("Linearized A error:", norm_error(A_true_out, A_lin_out))
print("Linearized B error:", norm_error(B_true_out, B_lin_out))
