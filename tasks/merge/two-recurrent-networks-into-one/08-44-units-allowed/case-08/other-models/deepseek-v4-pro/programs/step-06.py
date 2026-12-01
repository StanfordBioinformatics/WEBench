# WHY: Analyze gates at fixed point and explore subspace overlap between A and B
import numpy as np

data = np.load('/work/_public.npz')
A_W_ih = data['A_W_ih']
A_W_hh = data['A_W_hh']
A_b_ih = data['A_b_ih']
A_b_hh = data['A_b_hh']
A_V = data['A_V']
A_c = data['A_c']
B_W_ih = data['B_W_ih']
B_W_hh = data['B_W_hh']
B_b_ih = data['B_b_ih']
B_b_hh = data['B_b_hh']
B_V = data['B_V']
B_c = data['B_c']

def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

def find_fixed_point(W_ih, W_hh, b_ih, b_hh, H=64):
    W_ir = W_ih[0:H]
    W_hr = W_hh[0:H]
    b_ir = b_ih[0:H]
    b_hr = b_hh[0:H]
    W_iz = W_ih[H:2*H]
    W_hz = W_hh[H:2*H]
    b_iz = b_ih[H:2*H]
    b_hz = b_hh[H:2*H]
    W_in = W_ih[2*H:3*H]
    W_hn = W_hh[2*H:3*H]
    b_in = b_ih[2*H:3*H]
    b_hn = b_hh[2*H:3*H]
    
    h = np.zeros(H)
    for i in range(10000):
        r = sigmoid(b_ir + W_hr @ h + b_hr)
        z = sigmoid(b_iz + W_hz @ h + b_hz)
        n = tanh(b_in + r * (W_hn @ h + b_hn))
        h_new = (1 - z) * n + z * h
        diff = np.linalg.norm(h_new - h)
        h = h_new
        if diff < 1e-12:
            break
    # compute gates at fixed point
    r = sigmoid(b_ir + W_hr @ h + b_hr)
    z = sigmoid(b_iz + W_hz @ h + b_hz)
    n = tanh(b_in + r * (W_hn @ h + b_hn))
    return h, r, z, n

h_A, r_A, z_A, n_A = find_fixed_point(A_W_ih, A_W_hh, A_b_ih, A_b_hh)
h_B, r_B, z_B, n_B = find_fixed_point(B_W_ih, B_W_hh, B_b_ih, B_b_hh)

print("A reset gate r stats: min={:.4f}, max={:.4f}, mean={:.4f}, # near zero (<0.1): {}".format(
    np.min(r_A), np.max(r_A), np.mean(r_A), np.sum(r_A < 0.1)))
print("A update gate z stats: min={:.4f}, max={:.4f}, mean={:.4f}, # near one (>0.9): {}".format(
    np.min(z_A), np.max(z_A), np.mean(z_A), np.sum(z_A > 0.9)))
print("B reset gate r stats: min={:.4f}, max={:.4f}, mean={:.4f}, # near zero (<0.1): {}".format(
    np.min(r_B), np.max(r_B), np.mean(r_B), np.sum(r_B < 0.1)))
print("B update gate z stats: min={:.4f}, max={:.4f}, mean={:.4f}, # near one (>0.9): {}".format(
    np.min(z_B), np.max(z_B), np.mean(z_B), np.sum(z_B > 0.9)))

# Check the row space of V and its relation to the hidden state
# The outputs are y = V h + c. For each source, V is (4,64).
# We can find an orthonormal basis for the row space of V.
QA, RA = np.linalg.qr(A_V.T)  # (64,4)
QB, RB = np.linalg.qr(B_V.T)
print("\nA_V row space basis (first 4 columns of QA):")
print(QA[:,:4])
print("B_V row space basis:")
print(QB[:,:4])

# The output only depends on the projection of h onto these 4 directions.
# If we can ensure that the projected dynamics on these directions are correct,
# and the other directions don't matter for the output, we could in principle
# just keep a 4-dimensional state. But the recurrence uses the full state.
# However, the gates depend on W_hr h, etc. If we can also express those
# as functions of the 4-dimensional projected state, then we could have a 4-dim GRU.
# Is W_hr h a function of V h? In general no, unless the row space of W_hr is contained
# in the row space of V. Let's check.

# Project W_hr rows onto V row space.
# Compute the component of each row of W_hr that is orthogonal to row space of V.
# We can compute the projection matrix onto row space of V: P_V = V.T @ inv(V @ V.T) @ V
# But V may not be full row rank? It is 4x64, so row rank is 4 (singular values > 0).
# Actually, row rank is 4, so the row space is exactly 4-dimensional.
# We can compute an orthonormal basis U for the row space (columns of QA).
# Then the projection of a vector w onto the row space is U U^T w.
# So we can check how much of W_hr's rows lie in that subspace.
U_A = QA[:, :4]  # orthonormal basis for row space of V_A
# For each gate, compute the Frobenius norm of the projection onto the orthogonal complement
for name, W_hh, U in [('A', A_W_hh, U_A), ('B', B_W_hh, U_B)]:
    print(f"\n{name}:")
    for gate, idx in [('r', slice(0,64)), ('z', slice(64,128)), ('n', slice(128,192))]:
        W = W_hh[idx]  # (64,64)
        # Each row is a 64-dim vector. Project each row onto U.
        # proj = W @ U @ U.T? Actually, if U is (64,4) orthonormal, then the projection of a row vector w (1,64) onto span(U) is w @ U @ U.T (since w is row).
        # So the projected matrix is W @ U @ U.T.
        W_proj = W @ U @ U.T
        W_orth = W - W_proj
        norm_W = np.linalg.norm(W)
        norm_orth = np.linalg.norm(W_orth)
        print(f"  Gate {gate}: total norm {norm_W:.4f}, norm in output subspace {np.linalg.norm(W_proj):.4f}, norm orthogonal {norm_orth:.4f}, ratio orth/total {norm_orth/norm_W:.4f}")

# Also check if the W_ih and biases have any special structure.
# Let's look at the singular values of the full W_hh for A and B
U_A_full, s_A_full, Vt_A_full = np.linalg.svd(A_W_hh, full_matrices=False)
U_B_full, s_B_full, Vt_B_full = np.linalg.svd(B_W_hh, full_matrices=False)
print("\nA W_hh full singular values (top 10):", s_A_full[:10])
print("B W_hh full singular values (top 10):", s_B_full[:10])
print("A W_hh number > 1e-10:", np.sum(s_A_full > 1e-10))
print("B W_hh number > 1e-10:", np.sum(s_B_full > 1e-10))
