# WHY: Analyze the projected A GRU (PCA, r=22) by computing its linearized dynamics around zero state.
import numpy as np

# Load the pca candidate
cand = np.load('/work/answer_pca.npz')
W_ih = cand['W_ih']  # (132, 8)
W_hh = cand['W_hh']  # (132, 44)
b_ih = cand['b_ih']
b_hh = cand['b_hh']

# The A part is the first 22 units
H_A = 22
# Extract A's weights
def extract_part(W_ih, W_hh, b_ih, b_hh, start, H):
    new_W_ih = np.zeros((3*H, 8))
    new_W_hh = np.zeros((3*H, H))
    new_b_ih = np.zeros(3*H)
    new_b_hh = np.zeros(3*H)
    for g in range(3):
        new_W_ih[g*H:(g+1)*H, :] = W_ih[g*44 + start : g*44 + start + H, :]
        new_b_ih[g*H:(g+1)*H] = b_ih[g*44 + start : g*44 + start + H]
        new_b_hh[g*H:(g+1)*H] = b_hh[g*44 + start : g*44 + start + H]
        new_W_hh[g*H:(g+1)*H, :] = W_hh[g*44 + start : g*44 + start + H, start:start+H]
    return new_W_ih, new_W_hh, new_b_ih, new_b_hh

A_red_W_ih, A_red_W_hh, A_red_b_ih, A_red_b_hh = extract_part(W_ih, W_hh, b_ih, b_hh, 0, 22)
B_red_W_ih, B_red_W_hh, B_red_b_ih, B_red_b_hh = extract_part(W_ih, W_hh, b_ih, b_hh, 22, 22)

def sigmoid(x):
    return 1/(1+np.exp(-x))

def linearize_around_zero(W_ih, W_hh, b_ih, b_hh):
    H = W_hh.shape[1]
    h = np.zeros(H)
    x = np.zeros(8)
    r = sigmoid(W_ih[:H] @ x + b_ih[:H] + W_hh[:H] @ h + b_hh[:H])
    z = sigmoid(W_ih[H:2*H] @ x + b_ih[H:2*H] + W_hh[H:2*H] @ h + b_hh[H:2*H])
    u = W_ih[2*H:] @ x + b_ih[2*H:] + r * (W_hh[2*H:] @ h + b_hh[2*H:])
    n = np.tanh(u)
    dr = r*(1-r); dz = z*(1-z); dn = 1 - n**2
    W_ir=W_ih[:H]; W_iz=W_ih[H:2*H]; W_in=W_ih[2*H:]
    W_hr=W_hh[:H]; W_hz=W_hh[H:2*H]; W_hn=W_hh[2*H:]
    b_hr=b_hh[:H]; b_hz=b_hh[H:2*H]; b_hn=b_hh[2*H:]
    dr_dh = dr[:,None]*W_hr
    dz_dh = dz[:,None]*W_hz
    du_dh = r[:,None]*W_hn + (W_hn@h + b_hn)[:,None]*dr_dh
    dn_dh = dn[:,None]*du_dh
    A = - n[:,None]*dz_dh + (1-z)[:,None]*dn_dh + np.diag(z)
    return A, r, z, n

A_A_red, r, z, n = linearize_around_zero(A_red_W_ih, A_red_W_hh, A_red_b_ih, A_red_b_hh)
print("A reduced spectral radius:", max(abs(np.linalg.eigvals(A_A_red))))
print("A reduced r mean:", r.mean(), "z mean:", z.mean())

A_B_red, rB, zB, nB = linearize_around_zero(B_red_W_ih, B_red_W_hh, B_red_b_ih, B_red_b_hh)
print("B reduced spectral radius:", max(abs(np.linalg.eigvals(A_B_red))))
print("B reduced r mean:", rB.mean(), "z mean:", zB.mean())

# Also compute for the original source A for comparison
A_W_ih = W['A_W_ih']; A_W_hh = W['A_W_hh']; A_b_ih = W['A_b_ih']; A_b_hh = W['A_b_hh']
A_A_orig, _, _, _ = linearize_around_zero(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
print("Original A spectral radius:", max(abs(np.linalg.eigvals(A_A_orig))))
