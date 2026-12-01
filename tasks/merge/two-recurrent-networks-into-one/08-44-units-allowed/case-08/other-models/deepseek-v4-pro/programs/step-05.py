# WHY: Analyze the fixed point and linearization of source GRU A around zero input.
import numpy as np

data = np.load('/work/_public.npz')
A_W_ih = data['A_W_ih']
A_W_hh = data['A_W_hh']
A_b_ih = data['A_b_ih']
A_b_hh = data['A_b_hh']

# Extract gate parameters for A
H = 64
# r gate
W_ir = A_W_ih[0:H]       # (64,8)
W_hr = A_W_hh[0:H]       # (64,64)
b_ir = A_b_ih[0:H]       # (64,)
b_hr = A_b_hh[0:H]       # (64,)
# z gate
W_iz = A_W_ih[H:2*H]
W_hz = A_W_hh[H:2*H]
b_iz = A_b_ih[H:2*H]
b_hz = A_b_hh[H:2*H]
# n gate
W_in = A_W_ih[2*H:3*H]
W_hn = A_W_hh[2*H:3*H]
b_in = A_b_ih[2*H:3*H]
b_hn = A_b_hh[2*H:3*H]

# Find fixed point h for x=0
def sigmoid(u):
    return 1.0 / (1.0 + np.exp(-u))
def tanh(u):
    return np.tanh(u)

# Fixed point iteration
h = np.zeros(H)
for i in range(10000):
    r = sigmoid(b_ir + W_hr @ h + b_hr)
    z = sigmoid(b_iz + W_hz @ h + b_hz)
    n = tanh(b_in + r * (W_hn @ h + b_hn))
    h_new = (1 - z) * n + z * h
    diff = np.linalg.norm(h_new - h)
    h = h_new
    if diff < 1e-12:
        print(f"Fixed point converged in {i} iterations, diff={diff}")
        break
else:
    print(f"Did not converge, diff={diff}")

print("Fixed point h stats: min={}, max={}, mean={}".format(np.min(h), np.max(h), np.mean(h)))

# Compute Jacobian of the update around this fixed point with x=0
# The update function F(h) = (1-z) * n + z * h, where r,z,n depend on h.
# We need dF/dh at h*.
# We can compute numerically using finite differences, or analytically.
# Let's compute numerically for simplicity.
epsilon = 1e-6
n_input = H
J = np.zeros((H, H))
for j in range(H):
    h_plus = h.copy()
    h_plus[j] += epsilon
    r_plus = sigmoid(b_ir + W_hr @ h_plus + b_hr)
    z_plus = sigmoid(b_iz + W_hz @ h_plus + b_hz)
    n_plus = tanh(b_in + r_plus * (W_hn @ h_plus + b_hn))
    F_plus = (1 - z_plus) * n_plus + z_plus * h_plus
    h_minus = h.copy()
    h_minus[j] -= epsilon
    r_minus = sigmoid(b_ir + W_hr @ h_minus + b_hr)
    z_minus = sigmoid(b_iz + W_hz @ h_minus + b_hz)
    n_minus = tanh(b_in + r_minus * (W_hn @ h_minus + b_hn))
    F_minus = (1 - z_minus) * n_minus + z_minus * h_minus
    J[:, j] = (F_plus - F_minus) / (2 * epsilon)

# Eigenvalues of J
eigvals = np.linalg.eigvals(J)
print("Max absolute eigenvalue of J:", np.max(np.abs(eigvals)))
print("Spectral radius:", np.max(np.abs(eigvals)))

# Compute the observability Gramian of the linearized system (A=J, C=V)
# For discrete-time linear system: h_{t+1} = A h_t + B x_t, y_t = C h_t
# The observability Gramian W_o = sum_{k=0}^\infty (A^T)^k C^T C A^k
# Satisfies W_o = A^T W_o A + C^T C.
# We can solve the discrete Lyapunov equation.
from scipy.linalg import solve_discrete_lyapunov
A = J
C = data['A_V']  # (4,64)
# Solve for W_o
W_o = solve_discrete_lyapunov(A.T, C.T @ C)
# Check eigenvalues of W_o
eigvals_o = np.linalg.eigvalsh(W_o)
print("Observability Gramian eigenvalues (top 10):", np.sort(eigvals_o)[-10:])
print("Number of eigenvalues > 1e-8:", np.sum(eigvals_o > 1e-8))
# Similarly, controllability Gramian from B? B is the input matrix.
# For x=0, we need the linearization w.r.t x as well.
# Compute B matrix: dF/dx at (h*,0)
# F depends on x through r,z,n. Let's compute B numerically.
B = np.zeros((H, 8))
for j in range(8):
    x_plus = np.zeros(8)
    x_plus[j] = epsilon
    r_plus = sigmoid(W_ir @ x_plus + b_ir + W_hr @ h + b_hr)
    z_plus = sigmoid(W_iz @ x_plus + b_iz + W_hz @ h + b_hz)
    n_plus = tanh(W_in @ x_plus + b_in + r_plus * (W_hn @ h + b_hn))
    F_plus = (1 - z_plus) * n_plus + z_plus * h
    x_minus = np.zeros(8)
    x_minus[j] = -epsilon
    r_minus = sigmoid(W_ir @ x_minus + b_ir + W_hr @ h + b_hr)
    z_minus = sigmoid(W_iz @ x_minus + b_iz + W_hz @ h + b_hz)
    n_minus = tanh(W_in @ x_minus + b_in + r_minus * (W_hn @ h + b_hn))
    F_minus = (1 - z_minus) * n_minus + z_minus * h
    B[:, j] = (F_plus - F_minus) / (2 * epsilon)

# Controllability Gramian W_c = sum A^k B B^T (A^T)^k, satisfies W_c = A W_c A^T + B B^T
W_c = solve_discrete_lyapunov(A, B @ B.T)
eigvals_c = np.linalg.eigvalsh(W_c)
print("Controllability Gramian eigenvalues (top 10):", np.sort(eigvals_c)[-10:])
print("Number of eigenvalues > 1e-8:", np.sum(eigvals_c > 1e-8))

# Balanced truncation: compute Hankel singular values = sqrt(eig(W_c W_o))
from scipy.linalg import sqrtm
# W_c and W_o should be symmetric positive semi-definite
# Compute product
hankel_sv = np.sqrt(np.linalg.eigvalsh(W_c @ W_o))
# hankel_sv might have small negative due to numerical errors; take real and sort
hankel_sv = np.sort(np.real(hankel_sv))[::-1]
print("Hankel singular values (top 15):", hankel_sv[:15])
print("Number > 1e-8:", np.sum(hankel_sv > 1e-8))
