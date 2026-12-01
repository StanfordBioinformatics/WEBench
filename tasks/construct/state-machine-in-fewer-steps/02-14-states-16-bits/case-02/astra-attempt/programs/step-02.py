# WHY: Compile the supplied transitions algebraically, then bound coefficient
# and floating-point errors uniformly; no network inputs are evaluated.
import numpy as np

T0 = np.asarray(W["transition_zero"], dtype=np.float64)
T1 = np.asarray(W["transition_one"], dtype=np.float64)
initial = np.asarray(W["initial"], dtype=np.float64)
accept = np.asarray(W["accept"], dtype=np.float64)
E = np.asarray(W["encoding"], dtype=np.float64)
offset = np.asarray(W["offset"], dtype=np.float64)

n, length = 14, 16
width = 2*n + length
gate = 2.0

assert np.all((T0 == 0) | (T0 == 1))
assert np.all((T1 == 0) | (T1 == 1))
assert np.all(T0.sum(axis=1) == 1)
assert np.all(T1.sum(axis=1) == 1)
assert np.all((initial == 0) | (initial == 1)) and initial.sum() == 1
assert np.all((accept == 0) | (accept == 1))

# Desired initialization preactivation in original input coordinates:
# [initial@T0 - 2*x[0], initial@T1 + 2*x[0] - 2, x].
A = np.zeros((length, width), dtype=np.float64)
A[0, :n] = -gate
A[0, n:2*n] = gate
A[:, 2*n:] = np.eye(length, dtype=np.float64)
base = np.concatenate((initial @ T0,
                       initial @ T1 - gate,
                       np.zeros(length, dtype=np.float64)))

U = np.linalg.solve(E, A)
c = base - offset @ U

# Row-vector convention: h_new = ReLU(h @ recurrent + bias).
recurrent = np.zeros((width, width), dtype=np.float64)
recurrent[:n, :n] = T0
recurrent[n:2*n, :n] = T0
recurrent[:n, n:2*n] = T1
recurrent[n:2*n, n:2*n] = T1
recurrent[2*n + 1, :n] = -gate
recurrent[2*n + 1, n:2*n] = gate

# The register initially holds x[0:16]. Its second cell supplies the next
# unconsumed bit; each recurrence shifts the register left, appending zero.
for j in range(length - 1):
    recurrent[2*n + j + 1, 2*n + j] = 1.0

bias = np.zeros(width, dtype=np.float64)
bias[n:2*n] = -gate
V = np.zeros((width, 1), dtype=np.float64)
V[:n, 0] = accept
V[n:2*n, 0] = accept
d = np.zeros(1, dtype=np.float64)

# Weight-only residual measurements.
linear_residual = E @ U - A
constant_residual = offset @ U + c - base

# Conservative standard float64 error analysis, uniformly for all x in [0,1]^16.
# Extra factors cover rounding in evaluating these nonnegative bounds.
unit_roundoff = np.finfo(np.float64).eps / 2
def gamma(k):
    return (k * unit_roundoff) / (1 - k * unit_roundoff)

slack = 1.000001
absE, absU = np.abs(E), np.abs(U)
q_magnitude = slack * (absE.sum(axis=0) + np.abs(offset))
q_error = slack * gamma(2*length + 2) * q_magnitude

# Account for rounding when measuring the algebraic residuals themselves.
linear_residual_bound = slack * (
    np.abs(linear_residual)
    + gamma(2*length + 4) * (absE @ absU + np.abs(A))
)
constant_residual_bound = slack * (
    np.abs(constant_residual)
    + gamma(2*length + 4) * (
        np.abs(offset) @ absU + np.abs(c) + np.abs(base)
    )
)
initial_error = slack * (
    linear_residual_bound.sum(axis=0)
    + constant_residual_bound
    + q_error @ absU
    + gamma(2*length + 2) * (
        (q_magnitude + q_error) @ absU + np.abs(c)
    )
)

# The inactive initial branch has exact preactivation <= -1.
assert np.max(initial_error[:2*n]) < 1.0
state_l1_error = float(np.sum(initial_error[:2*n]))
bit_error = float(np.max(initial_error[2*n:]))

# Register shifts use only one coefficient 1 and are exact.
# A selected transition is nonexpansive in state L1 because rows are one-hot.
# The inactive branch remains zero whenever its preactivation error is < 1.
max_inactive_error = 0.0
for _ in range(length - 1):
    arithmetic_error = (
        slack * gamma(2*width + 2)
        * (5.0 + state_l1_error + gate*bit_error)
    )
    inactive_error = state_l1_error + gate*bit_error + arithmetic_error
    max_inactive_error = max(max_inactive_error, inactive_error)
    assert inactive_error < 1.0
    state_l1_error = slack * (
        state_l1_error + n*gate*bit_error + n*arithmetic_error
    )

output_error_bound = slack * (
    state_l1_error
    + gamma(2*width + 2) * (1.0 + state_l1_error)
)
assert output_error_bound < 1e-7

tensors = dict(U=U, c=c, W=recurrent, b=bias, V=V, d=d)
expected_shapes = dict(U=(16,44), c=(44,), W=(44,44),
                       b=(44,), V=(44,1), d=(1,))
for name, value in tensors.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))
assert sum(a.size for a in tensors.values()) == 2773
np.savez("/work/answer.npz", **tensors)

print("Construction block:")
print("maximum linear coefficient residual:", np.max(np.abs(linear_residual)))
print("maximum constant residual:", np.max(np.abs(constant_residual)))
print("uniform initial bit error bound:", bit_error)
print("maximum inactive-branch preactivation error bound:", max_inactive_error)
print("uniform final output error bound:", output_error_bound)
print("Saved /work/answer.npz; no forward evaluations performed.")
