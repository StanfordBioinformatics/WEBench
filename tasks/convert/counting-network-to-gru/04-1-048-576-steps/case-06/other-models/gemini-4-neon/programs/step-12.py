# WHY: Confirm non-binary r_t is solely the unused reset gate of unit 0 (const1), and complete all Counter 2, P2, R3, and weight checks on Pass 2.
import numpy as np

ans = np.load("/work/answer.npz")
X = np.load("/work/test_inputs.npy")
d = np.load("/work/pass_2.npz")
h = d["diag_c2__state"]
z = d["diag_c2__update_gate"]
r = d["diag_c2__reset_gate"]
n_gate = d["diag_c2__new_gate"]

# Identify which units have non-binary r_t
non_bin_r_units = [u for u in range(41) if np.any((r[:, :, u] != 0.0) & (r[:, :, u] != 1.0))]
print("Units with non-binary r_t (out of 0..40):", non_bin_r_units, "unique vals:", np.unique(r[:, :, non_bin_r_units]))
assert non_bin_r_units == [0]
assert np.all((z[:, :, :41] == 0.0) | (z[:, :, :41] == 1.0))
assert np.all((r[:, :, 1:41] == 0.0) | (r[:, :, 1:41] == 1.0))

# Verify ALL discrete units' state h_t and candidate n_t are STRICTLY 0.0 or 1.0
disc_idx = [0, 1] + list(range(2, 18)) + list(range(23, 31)) + list(range(32, 40))
h_disc = h[:, :, disc_idx]
n_disc = n_gate[:, :, disc_idx]
print(f"Non-exact-binary discrete h_t (out of {h_disc.size}): {np.sum((h_disc != 0.0) & (h_disc != 1.0))}")
print(f"Non-exact-binary discrete n_t (out of {n_disc.size}): {np.sum((n_disc != 0.0) & (n_disc != 1.0))}")
assert np.all((h_disc == 0.0) | (h_disc == 1.0))
assert np.all((n_disc == 0.0) | (n_disc == 1.0))

# Verify Counter 2 mod-109 transition invariant at EVERY step t=1..4096 across all 8 sequences
weights = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.float64)
p1 = h[:, :, 30]
c2_raw = (h[:, :, 32:39] * weights).sum(axis=-1)
p2 = h[:, :, 39]

assert np.all(c2_raw[:, 0] == 19.0)
assert np.all(p2[:, 0] == 0.0)

p1_prev = p1[:, :-1]
c2_prev = c2_raw[:, :-1]
c2_cur = c2_raw[:, 1:]
p2_cur = p2[:, 1:]

expected_overflow = (p1_prev == 1.0) & (c2_prev == 127.0)
expected_inc = (p1_prev == 1.0) & (c2_prev < 127.0)
expected_c2 = np.where(expected_overflow, 19.0, np.where(expected_inc, c2_prev + 1.0, c2_prev))
expected_p2 = expected_overflow.astype(np.float64)

assert np.array_equal(c2_cur, expected_c2), "Counter 2 transition mismatch!"
assert np.array_equal(p2_cur, expected_p2), "P2 pulse mismatch!"

visited_c2 = sorted(set(c2_raw.ravel().astype(int).tolist()))
assert visited_c2 == list(range(19, 128)), f"Missing Counter 2 states: {set(range(19, 128)) - set(visited_c2)}"
p2_per_seq = p2.sum(axis=1).astype(int)
print(f"Counter 2 mod-109 EXACT MATCH across all 8 seqs! All 109 states (19..127) visited!")
print(f"Total P2 overflows per seq: {p2_per_seq.tolist()} (total: {int(p2.sum())})")

# Verify R3 load accuracy and bit-for-bit hold stability across all 8 seqs!
alpha = 2.0 ** -16
r3 = h[:, :, 40]
assert np.all(r3[:, 0] == 0.0)

p2_prev = p2[:, :-1]
r3_prev = r3[:, :-1]
r3_cur = r3[:, 1:]

hold_mask = (p2_prev == 0.0)
r3_hold_drift = np.max(np.abs(r3_cur[hold_mask] - r3_prev[hold_mask]))
print(f"R3 bit-for-bit hold drift across {int(hold_mask.sum())} hold steps: {r3_hold_drift:.6e}")
assert r3_hold_drift == 0.0

load_ks, load_ts_minus1 = np.where(p2_prev == 1.0)
load_ts = load_ts_minus1 + 1
r3_loaded_vals = r3[load_ks, load_ts] / alpha
x_target_vals = X[load_ks, load_ts - 2, 2]
r3_load_err = np.max(np.abs(r3_loaded_vals - x_target_vals))
print(f"R3 load max abs error vs x_{{t-2}}[2] across all {len(load_ks)} loads: {r3_load_err:.6e}")
assert r3_load_err < 3e-10

# Check Counter 2 overflow timing: verify P2 fires on the exact step after the 109th P1 pulse!
for k in range(8):
    p1_times = np.where(p1[k] == 1.0)[0]  # 0-based indices
    p2_times = np.where(p2[k] == 1.0)[0]
    expected_p2_times = p1_times[108::109] + 1
    expected_p2_times = expected_p2_times[expected_p2_times < 4096]
    assert np.array_equal(p2_times, expected_p2_times), f"Seq {k} P2 timing mismatch!"
print("Verified: P2 fires at the exact step after every 109th P1 pulse across all 8 sequences!")

# Double check readout coefficients of P2 and R3 in V_g vs canonical source V_c!
V_mat = W["V"]
print("V_g[:, U_P2]       =", ans["V"][:, 39], "vs source V[:,8]*4   =", V_mat[:, 8] * 4.0)
print("V_g[:, U_R3]*alpha =", ans["V"][:, 40] * alpha, "vs source V[:,30]*16 =", V_mat[:, 30] * 16.0)
assert np.array_equal(ans["V"][:, 39], V_mat[:, 8] * 4.0)
assert np.array_equal(ans["V"][:, 40] * alpha, V_mat[:, 30] * 16.0)
print("ALL CHECKS PASSED WITH ZERO DISCREPANCIES!")
