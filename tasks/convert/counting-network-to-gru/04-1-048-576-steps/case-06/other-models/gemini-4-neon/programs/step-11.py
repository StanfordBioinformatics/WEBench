# WHY: Verify Counter 2 mod-109 wraparound, P2 pulses, R3 load/hold, and exact binary gate saturation from Pass 2 EXECUTE results, and verify weight identity with /work/answer.npz.
import numpy as np

ans = np.load("/work/answer.npz")
diag = np.load("/work/diag_c2.npz")

# Verify bit-for-bit identity of all non-Counter-1 rows and all of V, c between answer.npz and diag_c2.npz
H = 45
c1_rows = set(range(23, 30))  # only Counter 1's 7 bit units differ in z-gate
for name in ["W_ih", "W_hh", "b_ih", "b_hh"]:
    a, b = ans[name], diag[name]
    for g in range(3):
        for u in range(H):
            row = g * H + u
            if not (g == 1 and u in c1_rows):
                assert np.array_equal(a[row], b[row]), f"Mismatch in {name} gate {g} unit {u}"
assert np.array_equal(ans["V"], diag["V"])
assert np.array_equal(ans["c"], diag["c"])
print("Verified: /work/diag_c2.npz is BIT-FOR-BIT identical to /work/answer.npz everywhere except Counter 1 z-gate rows (units 23..29)!")

# Load Pass 2 EXECUTE results and test inputs
X = np.load("/work/test_inputs.npy")
d = np.load("/work/pass_2.npz")
h = d["diag_c2__state"]
z = d["diag_c2__update_gate"]
r = d["diag_c2__reset_gate"]
n_gate = d["diag_c2__new_gate"]
y = d["diag_c2__outputs"]

# 1. Verify ALL z_t and r_t on all 41 active units (0..40) are STRICTLY 0.0 or 1.0
z_act = z[:, :, :41]
r_act = r[:, :, :41]
print(f"Non-exact-binary z_t entries (out of {z_act.size}): {np.sum((z_act != 0.0) & (z_act != 1.0))}")
print(f"Non-exact-binary r_t entries (out of {r_act.size}): {np.sum((r_act != 0.0) & (r_act != 1.0))}")
assert np.all((z_act == 0.0) | (z_act == 1.0))
assert np.all((r_act == 0.0) | (r_act == 1.0))

# 2. Verify ALL discrete units' state h_t and candidate n_t are STRICTLY 0.0 or 1.0
disc_idx = [0, 1] + list(range(2, 18)) + list(range(23, 31)) + list(range(32, 40))
h_disc = h[:, :, disc_idx]
n_disc = n_gate[:, :, disc_idx]
print(f"Non-exact-binary discrete h_t (out of {h_disc.size}): {np.sum((h_disc != 0.0) & (h_disc != 1.0))}")
print(f"Non-exact-binary discrete n_t (out of {n_disc.size}): {np.sum((n_disc != 0.0) & (n_disc != 1.0))}")
assert np.all((h_disc == 0.0) | (h_disc == 1.0))
assert np.all((n_disc == 0.0) | (n_disc == 1.0))

# 3. Verify Counter 2 mod-109 transition invariant at EVERY step t=1..4096 across all 8 sequences
weights = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.float64)
p1 = h[:, :, 30]
c2_raw = (h[:, :, 32:39] * weights).sum(axis=-1)
p2 = h[:, :, 39]

# At t=1 (index 0): c2_raw == 19, p2 == 0
assert np.all(c2_raw[:, 0] == 19.0)
assert np.all(p2[:, 0] == 0.0)

# At t>=2 (indices 1..4095):
p1_prev = p1[:, :-1]
c2_prev = c2_raw[:, :-1]
c2_cur = c2_raw[:, 1:]
p2_cur = p2[:, 1:]

expected_overflow = (p1_prev == 1.0) & (c2_prev == 127.0)
expected_inc = (p1_prev == 1.0) & (c2_prev < 127.0)
expected_hold = (p1_prev == 0.0)

expected_c2 = np.where(expected_overflow, 19.0, np.where(expected_inc, c2_prev + 1.0, c2_prev))
expected_p2 = expected_overflow.astype(np.float64)

assert np.array_equal(c2_cur, expected_c2), "Counter 2 transition mismatch!"
assert np.array_equal(p2_cur, expected_p2), "P2 pulse mismatch!"

# Also verify ALL 109 states 19..127 of Counter 2 were visited AND wrapped around!
visited_c2 = sorted(set(c2_raw.ravel().astype(int).tolist()))
assert visited_c2 == list(range(19, 128)), f"Missing Counter 2 states: {set(range(19, 128)) - set(visited_c2)}"
p2_per_seq = p2.sum(axis=1).astype(int)
print(f"Counter 2 mod-109 EXACT MATCH across all 8 seqs! All 109 states (19..127) visited!")
print(f"Total P2 overflows per seq: {p2_per_seq.tolist()} (total: {int(p2.sum())})")

# 4. Verify R3 load accuracy and bit-for-bit hold stability across all 8 seqs!
alpha = 2.0 ** -16
r3 = h[:, :, 40]
d1 = h[:, :, 19]
assert np.all(r3[:, 0] == 0.0)

p2_prev = p2[:, :-1]
r3_prev = r3[:, :-1]
r3_cur = r3[:, 1:]

# Hold steps: P2(t-1) == 0 -> R3(t) == R3(t-1) bit-for-bit
hold_mask = (p2_prev == 0.0)
r3_hold_drift = np.max(np.abs(r3_cur[hold_mask] - r3_prev[hold_mask]))
print(f"R3 bit-for-bit hold drift across {int(hold_mask.sum())} hold steps: {r3_hold_drift:.6e}")
assert r3_hold_drift == 0.0

# Load steps: P2(t-1) == 1 -> R3(t) = tanh(d1(t-1)) ≈ alpha * x_{t-2}[2]
# Note index t_idx (0-based for step t = t_idx+1): x_{t-2}[2] is X[k, t_idx - 2, 2]
load_ks, load_ts_minus1 = np.where(p2_prev == 1.0)
load_ts = load_ts_minus1 + 1  # 0-based index of step t where R3 loads
# Check that R3[k, t] / alpha matches X[k, t-2, 2]
r3_loaded_vals = r3[load_ks, load_ts] / alpha
x_target_vals = X[load_ks, load_ts - 2, 2]
r3_load_err = np.max(np.abs(r3_loaded_vals - x_target_vals))
print(f"R3 load max abs error vs x_{{t-2}}[2] across all {len(load_ks)} loads: {r3_load_err:.6e}")
assert r3_load_err < 3e-10

# Also double check readout coefficients of P2 and R3 in V_g vs canonical source V_c!
W_mat, U_mat, b_vec, V_mat, c_vec = W["W"], W["U"], W["b"], W["V"], W["c"]
print("V_g[:, U_P2] =", ans["V"][:, 39], "vs source V[:,8]*4 =", V_mat[:, 8] * 4.0)
print("V_g[:, U_R3]*alpha =", ans["V"][:, 40] * alpha, "vs source V[:,30]*16 =", V_mat[:, 30] * 16.0)
assert np.array_equal(ans["V"][:, 39], V_mat[:, 8] * 4.0)
assert np.array_equal(ans["V"][:, 40] * alpha, V_mat[:, 30] * 16.0)
print("ALL CHECKS PASSED WITH ZERO DISCREPANCIES!")
