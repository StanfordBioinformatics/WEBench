# WHY: Construct weights from exact ReLU identities and box bounds, and bound
# approximation/roundoff errors without evaluating either network at any input.
import numpy as np
from itertools import product

S = np.load("/work/source_arrays.npz")
W1, d1 = S["src_W1"], S["src_b1"]
W2, d2 = S["src_W2"], S["src_b2"]
Vs, cs = S["src_V"], S["src_c"]
lo, hi = S["box_lo"], S["box_hi"]
eps = 2.0**-48

def affine_interval(A, b, lower, upper):
    pos, neg = np.maximum(A, 0), np.minimum(A, 0)
    return pos @ lower + neg @ upper + b, pos @ upper + neg @ lower + b

first_lo, first_hi = affine_interval(W1, d1, lo, hi)
assert first_lo[1] > 0

reps = np.array([0, 2, 3, 5])
groups = [(0,0,1.), (4,0,-1.), (2,1,1.), (8,1,-4.),
          (3,2,1.), (7,2,-1.), (5,3,1.), (6,3,-2.)]
for row, group, factor in groups:
    assert np.array_equal(W1[row], factor * W1[reps[group]])
    assert d1[row] == factor * d1[reps[group]]

# Softsign passes scaled coordinates. Rescaling gives
# xbar_i = x_i / (1 + eps*abs(x_i)), which stays in this box.
assert np.all(lo <= 0) and np.all(hi >= 0)
A1 = np.zeros((10,5))
A1[:5] = eps * np.eye(5)
b1 = np.zeros(10)

# First abs layer: four absolute preactivations and five positive coordinates.
shift = 1.0 - lo
A2 = np.zeros((12,10))
b2 = np.zeros(12)
A2[:4,:5] = W1[reps] / eps
b2[:4] = d1[reps]
A2[4:9,:5] = np.eye(5) / eps
b2[4:9] = shift

# Exact identity h1 = H*g2 + h0, for the rescaled input xbar.
H = np.zeros((9,12))
h0 = np.zeros(9)
for row, group, factor in groups:
    H[row,group] = abs(factor) / 2
    H[row,4:9] = W1[row] / 2
    h0[row] = (d1[row] - W1[row] @ shift) / 2
H[1,4:9] = W1[1]
h0[1] = d1[1] - W1[1] @ shift

P = W2 @ H
p0 = W2 @ h0 + d2

# Three affine correction channels implement 0.5*Vs*p.
R = 0.5 * Vs @ P
r0 = 0.5 * Vs @ p0
tlo, thi = first_lo[reps], first_hi[reps]
glo = np.zeros(12)
ghi = np.zeros(12)
glo[:4] = np.where((tlo <= 0) & (thi >= 0), 0,
                   np.minimum(np.abs(tlo), np.abs(thi)))
ghi[:4] = np.maximum(np.abs(tlo), np.abs(thi))
glo[4:9], ghi[4:9] = lo + shift, hi + shift
corr_lo, corr_hi = affine_interval(R, r0, glo, ghi)
padding = np.ceil(np.maximum(0, 1 - corr_lo))

A3 = np.zeros((14,12))
b3 = np.zeros(14)
A3[:10], b3[:10] = P, p0
A3[10:13], b3[10:13] = R, r0 + padding
V = np.zeros((3,14))
V[:,:10] = 0.5 * Vs
V[np.arange(3), 10 + np.arange(3)] = 1
c = cs - padding

answer = dict(A1=A1, b1=b1, A2=A2, b2=b2,
              A3=A3, b3=b3, V=V, c=c)
for name, value in answer.items():
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e15
np.savez("/work/answer.npz", **answer)

# Global absolute error from the softsign coordinate distortion.
xbound = np.maximum(np.abs(lo), np.abs(hi))
coordinate_error = eps * xbound**2
lipschitz_matrix = np.abs(Vs) @ np.abs(W2) @ np.abs(W1)
analytic_error = lipschitz_matrix @ coordinate_error

# Conservative domain-wide floating-point propagation budget.
# gamma_64 overestimates the operation count in each affine/activation step.
u = np.finfo(np.float64).eps / 2
gamma = 64*u / (1-64*u)
def affine_budget(A, b, magnitude, error):
    propagated = np.abs(A) @ error
    bound = np.abs(A) @ magnitude + np.abs(b)
    err = propagated + gamma * (bound + propagated) + 1e-300
    return bound, err

def rounding_budget(layers, head, softsign_first=False):
    magnitude, error = xbound.copy(), np.zeros(5)
    for i, (A, b) in enumerate(layers):
        magnitude, error = affine_budget(A, b, magnitude, error)
        if i == 0 and softsign_first:
            error += gamma * (magnitude + error) + 1e-300
            magnitude = magnitude / (1 + magnitude)
    return affine_budget(*head, magnitude, error)[1]

target_round = rounding_budget(
    [(A1,b1),(A2,b2),(A3,b3)], (V,c), softsign_first=True)
source_round = rounding_budget([(W1,d1),(W2,d2)], (Vs,cs))
total_budget = analytic_error + target_round + source_round

print("First-layer box bounds:", first_lo, first_hi)
print("Positive correction margins:", corr_lo + padding)
print("Softsign approximation error bound:", analytic_error)
print("Conservative combined error budget:", total_budget)
print("Largest submitted weight:",
      max(np.max(np.abs(v)) for v in answer.values()))
print("Used channels: 5 / 10, 9 / 12, 13 / 14")
assert np.max(total_budget) < 1e-5

# Prepare box corners for EXECUTE; no network is evaluated here.
corners = np.array(list(product(*zip(lo, hi))), dtype=np.float64)
for i in range(4):
    np.save(f"/work/corners_{i}.npy", corners[8*i:8*(i+1)])
np.savez("/work/construction_bounds.npz",
         analytic_error=analytic_error, total_budget=total_budget,
         correction_margins=corr_lo+padding)
