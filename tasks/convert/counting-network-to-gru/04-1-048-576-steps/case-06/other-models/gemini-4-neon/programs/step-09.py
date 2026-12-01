# WHY: Analyze Pass 1 outputs and hidden states to verify exact match between /work/answer.npz and source across all 8 sequences and 4096 steps.
import numpy as np

d = np.load("/work/pass_1.npz")
y_src = d["source__outputs"]
h_src = d["source__state"]
y_gru = d["answer__outputs"]
h_gru = d["answer__state"]

diff = np.abs(y_gru - y_src)
print(f"Overall max abs error: {diff.max():.6e}")
print(f"Overall RMS error:     {np.sqrt(np.mean(diff**2)):.6e}")
print("Max error per output:", [f"{diff[:, :, j].max():.6e}" for j in range(4)])
print("Max error per seq:   ", [f"{diff[k].max():.6e}" for k in range(8)])

# Check first 10 steps explicitly on seq 0 and seq 6
print("Max error at t=1..10:", [f"{diff[:, t, :].max():.6e}" for t in range(10)])

# Check exactness of ALL discrete GRU units (must be strictly 0.0 or 1.0!)
disc_idx = [0, 1] + list(range(2, 18)) + list(range(23, 31)) + list(range(32, 40))
disc_vals = h_gru[:, :, disc_idx]
not_binary = np.sum((disc_vals != 0.0) & (disc_vals != 1.0))
print(f"Non-exact-binary entries in discrete GRU units (out of {disc_vals.size}): {not_binary}")

# Check unused units 41..44 are strictly 0.0
print(f"Max abs in unused units 41..44: {np.max(np.abs(h_gru[:, :, 41:])):.6e}")

# Verify DFA coverage (all 16 transition units fired at least once!)
dfa_counts = h_gru[:, :, 2:18].sum(axis=(0, 1))
print("DFA transition fire counts (all 16 units):", dfa_counts.astype(int).tolist())
assert np.all(dfa_counts > 0), "Some DFA transition was not exercised!"

# Verify Counter 1 pulses and exact state match vs source u[32] (scale 8) and u[41] (scale 8)
p1_src = h_src[:, :, 32] / 8.0
c1_src = h_src[:, :, 41] / 8.0
p1_gru = h_gru[:, :, 30]
weights = np.array([1, 2, 4, 8, 16, 32, 64], dtype=np.float64)
c1_gru_raw = (h_gru[:, :, 23:30] * weights).sum(axis=-1)  # in [43, 127]
c1_gru_mod = (c1_gru_raw - 43.0) % 85.0
assert np.array_equal(p1_gru, p1_src), "P1 mismatch!"
assert np.array_equal(c1_gru_mod, c1_src % 85.0), "Counter 1 state mismatch!"
print(f"Counter 1 EXACT MATCH! Total P1 pulses across 8 seqs: {int(p1_gru.sum())} (seq 6 alone: {int(p1_gru[6].sum())})")

# Verify Counter 2 state match vs source u[16] (scale 4) and u[8] (scale 4)
p2_src = h_src[:, :, 8] / 4.0
c2_src = h_src[:, :, 16] / 4.0
p2_gru = h_gru[:, :, 39]
c2_gru_raw = (h_gru[:, :, 32:39] * weights).sum(axis=-1)  # in [19, 127]
c2_gru_mod = (c2_gru_raw - 19.0) % 109.0
assert np.array_equal(p2_gru, p2_src), "P2 mismatch!"
assert np.array_equal(c2_gru_mod, c2_src % 109.0), "Counter 2 state mismatch!"
print(f"Counter 2 EXACT MATCH! Max Counter 2 count reached (seq 6): {int(c2_src[6].max())} (raw GRU bits: {int(c2_gru_raw[6].min())}..{int(c2_gru_raw[6].max())})")

# Verify R1 bit-for-bit hold stability from t=2 (index 1) to t=4096 (index 4095)
r1_drift = np.max(np.abs(h_gru[:, 1:, 22] - h_gru[:, 1:2, 22]))
print(f"R1 bit-for-bit hold drift over 4095 steps: {r1_drift:.6e}")
assert r1_drift == 0.0

# Verify R2 bit-for-bit hold stability between P1 pulses
# Wherever P1(t-1) == 0, R2(t) MUST equal R2(t-1) bit-for-bit!
p1_prev = np.concatenate([np.zeros((8, 1)), p1_gru[:, :-1]], axis=1)
r2_prev = np.concatenate([np.zeros((8, 1)), h_gru[:, :-1, 31]], axis=1)
hold_mask = (p1_prev == 0.0)
r2_hold_drift = np.max(np.abs(h_gru[:, :, 31][hold_mask] - r2_prev[hold_mask]))
print(f"R2 bit-for-bit hold drift across all non-load steps: {r2_hold_drift:.6e}")
assert r2_hold_drift == 0.0
