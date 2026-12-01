# WHY: Construct the stated rail/phase circuit from the supplied weights and certify uniform bounds; no network is evaluated.
import json
import numpy as np

P = np.load("/work/program.npz")
E, o = P["encoding"], P["offset"]
T0, T1 = P["transition_zero"], P["transition_one"]
initial, accept = P["initial"], P["accept"]

# Use a dyadic approximate inverse. Its accuracy is certified using integer arithmetic.
Eint = np.rint(16 * E).astype(np.int64)
oint = np.rint(4 * o).astype(np.int64)
assert np.array_equal(E, Eint / 16)
assert np.array_equal(o, oint / 4)
Rint = np.rint(np.linalg.inv(E) * (1 << 20)).astype(np.int64)
residual_num = Eint @ Rint - (1 << 24) * np.eye(16, dtype=np.int64)
rho_num = int(np.max(np.sum(np.abs(residual_num), axis=0)))
rho = rho_num / (1 << 24)
assert rho_num * 8 < (1 << 24)

# Layout: rails 0:32; state 32:46; zero gates 46:60; one gates 60:74.
S = np.arange(32, 46)
G0 = np.arange(46, 60)
G1 = np.arange(60, 74)
U = np.zeros((16, 74), dtype=np.float64)
c = np.zeros(74, dtype=np.float64)
Wr = np.zeros((74, 74), dtype=np.float64)
b = np.zeros(74, dtype=np.float64)
V = np.zeros((74, 1), dtype=np.float64)
d = np.zeros(1, dtype=np.float64)

# z = 2(q-o)R. Rails are ReLU(z-1/2), ReLU(z-3/2).
U[:, 0:32:2] = Rint / (1 << 19)
U[:, 1:32:2] = Rint / (1 << 19)
offset_num = oint @ Rint
c0_num = -offset_num - (1 << 20)
c1_num = -offset_num - 3 * (1 << 20)
c[0:32:2] = c0_num / (1 << 21)
c[1:32:2] = c1_num / (1 << 21)
c[S] = initial

# Shift the rails one position each recurrence; zero-fill the last position.
Wr[np.arange(1, 32), np.arange(31)] = 1

# Let p=sum(S), r=rail[0]-rail[1].
# G0' = ReLU(S-r+2p-2), G1' = ReLU(S+r+2p-3).
phase_and_state = 2 * np.ones((14, 14)) + np.eye(14)
Wr[np.ix_(S, G0)] = phase_and_state
Wr[np.ix_(S, G1)] = phase_and_state
Wr[0, G0], Wr[1, G0] = -1, 1
Wr[0, G1], Wr[1, G1] = 1, -1
b[G0], b[G1] = -2, -3

# The other half-cycle applies the selected transition.
Wr[np.ix_(G0, S)] = T0
Wr[np.ix_(G1, S)] = T1
V[S, 0] = accept

# Uniform certificate:
# |(x E R)_j-x_j| <= rho < 1/8 for every Boolean x.
# Thus zero-bit rails are both zero; one-bit rails differ by exactly 1,
# with first rail in (1.25,1.75), second in (0.25,0.75).
# On inactive half-cycles r lies in [-1.75,0.75], so both gates vanish.
# On active half-cycles p=1 and r is the next bit, giving exact one-hot gates.

# Certify float64 exactness: all initialization values lie on a 2^-23 grid,
# and absolute bounds for every dot-product accumulator are below 2^53 grid units.
grid = 1 << 23
assert np.array_equal(U * grid, np.rint(U * grid))
assert np.array_equal(c * grid, np.rint(c * grid))
assert np.array_equal(Wr, np.rint(Wr))
assert np.array_equal(b, np.rint(b))

qlo_num = 4 * oint + np.minimum(Eint, 0).sum(axis=0)
qhi_num = 4 * oint + np.maximum(Eint, 0).sum(axis=0)
qabs_num = np.maximum(np.abs(qlo_num), np.abs(qhi_num))
dot_abs_num = qabs_num @ np.abs(Rint)
init_acc_bound = max(
    int(np.max(dot_abs_num + 4 * np.abs(c0_num))),
    int(np.max(dot_abs_num + 4 * np.abs(c1_num))),
    grid,
)
encoding_acc_bound = int(np.max(np.abs(Eint).sum(axis=0) + 4 * np.abs(oint)))

# This is an invariant-domain bound, not an activation for an input.
hidden_upper_grid = np.full(74, grid, dtype=np.int64)
hidden_upper_grid[:32] = 7 * grid // 4
rec_acc_bound = int(np.max(
    hidden_upper_grid @ np.abs(Wr).astype(np.int64)
    + grid * np.abs(b).astype(np.int64)
))
out_acc_bound = int(np.max(
    hidden_upper_grid @ np.abs(V).astype(np.int64)
    + grid * np.abs(d).astype(np.int64)
))
assert max(encoding_acc_bound, init_acc_bound, rec_acc_bound, out_acc_bound) < (1 << 53)

weights = {"U": U, "c": c, "W": Wr, "b": b, "V": V, "d": d}
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in weights.values())
assert sum(a.size for a in weights.values()) == 6883
np.savez("/work/answer.npz", **weights)

certificate = {
    "inverse_residual_column_l1_numerator": rho_num,
    "inverse_residual_denominator": 1 << 24,
    "uniform_decoding_error_bound": rho,
    "required_bound": 0.125,
    "initialization_grid_denominator": grid,
    "encoding_absolute_accumulator_bound_in_sixteenths": encoding_acc_bound,
    "initialization_absolute_accumulator_bound_in_grid_units": init_acc_bound,
    "recurrence_absolute_accumulator_bound_in_grid_units": rec_acc_bound,
    "output_absolute_accumulator_bound_in_grid_units": out_acc_bound,
    "exact_integer_limit": 1 << 53,
}
with open("/work/certificate.json", "w") as f:
    json.dump(certificate, f, indent=2)
print(json.dumps(certificate, indent=2))
print("Saved /work/answer.npz; 6883 float64 parameters.")
