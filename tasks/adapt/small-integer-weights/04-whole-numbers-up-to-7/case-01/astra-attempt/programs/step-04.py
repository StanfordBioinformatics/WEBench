# WHY: Certify a uniform error bound from weight residuals, ReLU's Lipschitz property, and affine roundoff bounds.
import numpy as np
S = np.load("/work/source_weights.npz")
A = np.load("/work/answer.npz")
G = np.load("/work/gauge_certificate.npz")
u = np.finfo(np.float64).eps / 2

def gamma(n):
    return n*u/(1-n*u)

def residual_bound(P, Q, R=None):
    # Upper bound on the exact residual of these stored floating-point coefficients.
    value = P @ Q
    magnitude = np.abs(P) @ np.abs(Q)
    if R is not None:
        value = value - R
        magnitude = magnitude + np.abs(R)
    return (np.abs(value) + gamma(2*P.shape[1]+3)*magnitude) * (1+1e-10)

T1 = np.zeros((9, 7))
for i, g in enumerate(G["group1"].astype(int)):
    T1[i, g] = G["scales1"][i] / G["k"][g]
T2 = np.zeros((8, 6))
for i, g in enumerate(G["group2"].astype(int)):
    T2[i, g] = G["scales2"][i] / G["q"][g]
D = np.diag(S["out_scale"])
assert np.all(T1 >= 0) and np.all(T2 >= 0)

R1 = residual_bound(T1, A["A1"], S["W1"])
r1 = residual_bound(T1, A["a1"], S["b1"])
R2 = residual_bound(np.column_stack([S["W2"], -T2]),
                    np.row_stack([T1, A["A2"]]))
r2 = residual_bound(T2, A["a2"], S["b2"])
R3 = residual_bound(np.column_stack([S["W3"], -D]),
                    np.row_stack([T2, A["A3"]]))
r3 = residual_bound(D, A["a3"], S["b3"])

# Absolute activation bounds over the whole box, not activations at any input.
H1 = 4*np.sum(np.abs(A["A1"]), axis=1) + np.abs(A["a1"])
H2 = np.abs(A["A2"]) @ H1 + np.abs(A["a2"])

source_affine1_bound = 4*np.sum(np.abs(S["W1"]), axis=1) + np.abs(S["b1"])
E1 = 4*np.sum(R1, axis=1) + r1 + gamma(12)*source_affine1_bound
source_affine2_bound = np.abs(S["W2"]) @ (T1 @ H1 + E1) + np.abs(S["b2"])
E2 = np.abs(S["W2"]) @ E1 + R2 @ H1 + r2 + gamma(20)*source_affine2_bound
source_affine3_bound = np.abs(S["W3"]) @ (T2 @ H2 + E2) + np.abs(S["b3"])
E3 = np.abs(S["W3"]) @ E2 + R3 @ H2 + r3 + gamma(18)*source_affine3_bound
E3 *= 1+1e-8

print("Uniform absolute output-error bounds on [-4,4]^5:", E3)
print("Maximum bound:", np.max(E3))
assert np.all(E3 < 1e-6)
for key in A.files:
    assert A[key].dtype == np.float64
    assert np.all(A[key] == np.rint(A[key]))
    assert np.max(np.abs(A[key])) <= 7
print("Integer and magnitude assertions passed.")
np.savez("/work/uniform_error_certificate.npz", T1=T1, T2=T2, error_bound=E3)
