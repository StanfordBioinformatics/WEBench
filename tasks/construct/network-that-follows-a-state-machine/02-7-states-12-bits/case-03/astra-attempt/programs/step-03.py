# WHY: Build the stated circuit directly from the program and certify a uniform numerical-error bound; no network is evaluated.
import numpy as np
import sympy as sp

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
off = np.asarray(W["offset"], dtype=np.float64)

assert np.all((T0 == 0) | (T0 == 1)) and np.all(T0.sum(axis=1) == 1)
assert np.all((T1 == 0) | (T1 == 1)) and np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Layout: R=0:24, S=24:31, G0=31:38, G1=38:45.
# Initially R=(x_0,0,x_1,0,...,x_11,0), S=initial, G0=G1=0.
U = np.zeros((12,45), dtype=np.float64)
c = np.zeros(45, dtype=np.float64)
Wr = np.zeros((45,45), dtype=np.float64)
b = np.zeros(45, dtype=np.float64)
V = np.zeros((45,1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

decode = np.linalg.solve(E, np.eye(12))
U[:, 0:24:2] = decode
c[0:24:2] = -(off @ decode)
c[24:31] = initial

# R'_j=R_{j+1}; R'_23=0.
for j in range(23):
    Wr[j+1, j] = 1.0

# G0'=ReLU(S-R_0), G1'=ReLU(S+R_0-1).
for j in range(7):
    Wr[24+j, 31+j] = 1.0
    Wr[0, 31+j] = -1.0
    Wr[24+j, 38+j] = 1.0
    Wr[0, 38+j] = 1.0
    b[38+j] = -1.0

# S'=G0 T0 + G1 T1. Read acceptance from S after step 24.
Wr[31:38, 24:31] = T0
Wr[38:45, 24:31] = T1
V[24:31, 0] = accept

np.savez("/work/answer.npz", U=U, c=c, W=Wr, b=b, V=V, d=d)

# Exact rational analysis of the stored float64 decoding coefficients.
def rational_matrix(a):
    a = np.asarray(a)
    if a.ndim == 1:
        return sp.Matrix([sp.Rational(float(v)) for v in a])
    return sp.Matrix([[sp.Rational(float(v)) for v in row] for row in a])

Er = rational_matrix(E)
Dr = rational_matrix(decode)
orow = rational_matrix(off).T
cr = rational_matrix(c[0:24:2]).T
residual = Er * Dr - sp.eye(12)
affine_residual = orow * Dr + cr
qbound = [
    abs(orow[0,j]) + sum(abs(Er[i,j]) for i in range(12))
    for j in range(12)
]

# The encoded Boolean inputs are exact: all encoding/offset entries
# are small multiples of 1/8. This is an all-domain arithmetic check.
assert all((8*v).q == 1 for v in list(Er) + list(orow))
assert max(qbound) < 2**40

u = sp.Rational(1, 2**53)
def gamma(n):
    return n*u / (1-n*u)

decode_bounds = []
exact_residual_bounds = []
for j in range(12):
    r = sum(abs(residual[i,j]) for i in range(12)) + abs(affine_residual[0,j])
    magnitude = sum(qbound[i]*abs(Dr[i,j]) for i in range(12)) + abs(cr[0,j])
    exact_residual_bounds.append(r)
    decode_bounds.append(r + gamma(26)*magnitude)
delta = max(decode_bounds)

# Phase separation is exact even with rounding:
# even steps have zero gates; odd steps have zero state;
# dummy shift-register entries remain exactly zero.
#
# Uniform L1 error after each pair:
# gate_error <= 2*e + 14*delta + g*(23+2*e+14*delta)
# new_e <= (1+g)*gate_error + g.
# gamma(92) conservatively covers every 45-term affine operation.
g = gamma(92)
e = sp.Rational(0)
for _ in range(12):
    gate_error = 2*e + 14*delta + g*(23 + 2*e + 14*delta)
    e = (1+g)*gate_error + g
output_error_bound = e + g*(1+e)
assert output_error_bound < sp.Rational(1, 10**7)

print("BUILD_AND_BOUND")
print("Encoding condition number:", np.linalg.cond(E))
print("Max exact affine decoding residual bound:", float(max(exact_residual_bounds)))
print("Uniform recovered-bit error bound:", float(delta))
print("Uniform final output error bound:", float(output_error_bound))
print("All submitted tensors float64:", all(a.dtype == np.float64 for a in (U,c,Wr,b,V,d)))
print("Saved /work/answer.npz; no forward evaluations performed.")

with open("/work/design_certificate.txt", "w") as f:
    f.write("Layout: R[0:24], S[24:31], G0[31:38], G1[38:45].\n")
    f.write("R starts (x0,0,...,x11,0) and shifts left each recurrence.\n")
    f.write("G0'=relu(S-R0), G1'=relu(S+R0-1), S'=G0*T0+G1*T1.\n")
    f.write("At even step 2k, S is the state after k bits and both gates are zero.\n")
    f.write("At odd steps, S is zero and gates encode the selected transition.\n")
    f.write("Final output reads S*accept after 24 recurrences.\n")
    f.write("Recovered-bit error bound (exact rational): " + str(delta) + "\n")
    f.write("Output error bound (exact rational): " + str(output_error_bound) + "\n")
