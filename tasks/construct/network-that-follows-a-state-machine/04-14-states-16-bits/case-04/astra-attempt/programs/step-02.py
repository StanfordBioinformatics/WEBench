# WHY: Compile the DFA analytically and bound numerical error over the entire
# Boolean domain using exact affine residuals and operation-roundoff bounds.
# This does not compute network outputs or activations for particular inputs.
import numpy as np
import sympy as sp

z = np.load("/work/supplied.npz")
E, o = z["encoding"], z["offset"]
T0, T1 = z["transition_zero"], z["transition_one"]
initial, accept = z["initial"], z["accept"]

assert np.all(E * 16 == np.rint(E * 16))
assert np.all(o * 16 == np.rint(o * 16))
assert np.max(np.sum(np.abs(E * 16), axis=0) + np.abs(o * 16)) < 2**40

Er = sp.Matrix([[sp.Rational(float(v)) for v in row] for row in E])
orr = sp.Matrix(1, 16, [sp.Rational(float(v)) for v in o])
inv_exact = Er.inv()
inv = np.array(inv_exact.tolist(), dtype=np.float64)
invr = sp.Matrix([[sp.Rational(float(v)) for v in row] for row in inv])
bias_exact = -orr * invr
bias = np.array([float(v) for v in bias_exact], dtype=np.float64)
biasr = sp.Matrix(1, 16, [sp.Rational(float(v)) for v in bias])

# Layout: A[0:16], B[16:32], S[32:46], G0[46:60], G1[60:74].
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
R = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

U[:, :16] = inv
c[:16] = bias
c[32:46] = initial

# At even times A holds the unread suffix; at odd times B holds it.
R[0:16, 16:32] = np.eye(16)
for j in range(15):
    R[16 + j + 1, j] = 1.0

# At even times S is active; at odd times the selected gate block is active.
for j in range(14):
    R[32 + j, 46 + j] = 1.0
    R[0, 46 + j] = -1.0
    R[32 + j, 60 + j] = 1.0
    R[0, 60 + j] = 1.0
    b[60 + j] = -1.0
R[46:60, 32:46] = T0
R[60:74, 32:46] = T1
V[32:46, 0] = accept
np.savez("/work/answer.npz", U=U, c=c, W=R, b=b, V=V, d=d)

# Exact residual of the stored decoder, bounded over x in [0,1]^16.
F = Er * invr - sp.eye(16)
r = orr * invr + biasr
affine_bounds = []
for j in range(16):
    lo = r[j] + sum(min(F[i, j], 0) for i in range(16))
    hi = r[j] + sum(max(F[i, j], 0) for i in range(16))
    affine_bounds.append(max(abs(lo), abs(hi)))
affine_bound = max(affine_bounds)

# q is exactly representable: all contributing terms are small multiples of 1/16.
qlo = o + np.minimum(E, 0).sum(axis=0)
qhi = o + np.maximum(E, 0).sum(axis=0)
qabs = np.maximum(np.abs(qlo), np.abs(qhi))
qabsr = [sp.Rational(float(v)) for v in qabs]
u = sp.Rational(1, 2**53)
def gamma(n):
    return n*u/(1-n*u)

decoder_bounds = []
for j in range(16):
    dot_abs = sum(qabsr[i] * abs(invr[i, j]) for i in range(16))
    roundoff = gamma(16)*dot_abs + u*((1+gamma(16))*dot_abs + abs(biasr[j]))
    decoder_bounds.append(affine_bounds[j] + roundoff)
eps = max(decoder_bounds)

# Generic L1 error certificate, using 74-term dot-product bounds even for
# sparse recurrent columns. Inactive banks stay exactly zero.
err = sp.Rational(0)
for _ in range(16):
    gate_round = gamma(75) * (2*(1+err) + 28*(1+eps) + 14)
    gate_err = 2*err + 28*eps + gate_round
    err = gate_err + gamma(74)*(1+gate_err)
output_bound = err + gamma(74)*(1+err)

print("Exact-affine decoder residual bound:", float(affine_bound))
print("Decoder error including rounding:", float(eps))
print("Uniform output error certificate:", float(output_bound))
print("Certificate below 1e-7:", bool(output_bound < sp.Rational(1, 10**7)))
print("Written: /work/answer.npz")
np.savez("/work/error_certificate.npz",
         affine_bound=np.array(float(affine_bound)),
         decoder_bound=np.array(float(eps)),
         output_bound=np.array(float(output_bound)))
