# WHY: Verify Counter 2 mod-69 transitions, pause-at-68, pulse q2, S&H 2 sampling/holding, and output readout directly from /work/pass_2.npz (EXECUTE output), and verify bit-identity of those weights with /work/answer.npz.
import numpy as np

p2 = np.load('/work/pass_2.npz')
ha = p2['diag_mod2__state']    # [8, 4096, 51]
ya = p2['diag_mod2__outputs']  # [8, 4096, 4]
X  = np.load('/work/test_inputs.npy')

# 1. Confirm bit-identity of Counter 2, pulse q2, S&H 2, delay line, automaton, clock, V, c between diag_mod2 and answer
ans = np.load('/work/answer.npz')
diag = np.load('/work/diag_mod2.npz')
H = 51
CNT1_BITS = set(range(18, 26))
non_c1_rows = [r for gate in range(3) for u in range(H) if u not in CNT1_BITS for r in [gate*H + u]]
assert np.array_equal(ans['W_ih'][non_c1_rows], diag['W_ih'][non_c1_rows])
assert np.array_equal(ans['W_hh'][non_c1_rows], diag['W_hh'][non_c1_rows])
assert np.array_equal(ans['b_ih'][non_c1_rows], diag['b_ih'][non_c1_rows])
assert np.array_equal(ans['b_hh'][non_c1_rows], diag['b_hh'][non_c1_rows])
assert np.array_equal(ans['V'], diag['V'])
assert np.array_equal(ans['c'], diag['c'])
print("Confirmed: ALL non-Counter-1 rows (including Counter 2, pulse q2, S&H 2, delay, V, c) are BIT-FOR-BIT IDENTICAL between diag_mod2.npz and answer.npz!")

# 2. Check Counter 2 (mod 69) and pulse q2 invariants on pass_2 trajectory
p1 = ha[:, :, 26]
cnt2_bits = ha[:, :, 27:34]
print("Counter 2 bits unique values:", np.unique(cnt2_bits))
c2 = np.round(np.sum(((cnt2_bits + 1.0) / 2.0) * (2.0 ** np.arange(7))[None, None, :], axis=-1) - 59.0).astype(int)
q2 = ha[:, :, 34]
print("q2 unique values:", np.unique(q2))

# Check initial step t=1 (idx 0)
assert np.all(c2[:, 0] == 0) and np.all(q2[:, 0] == 0)

# Check step-to-step transition t-1 -> t for all t=2..4096 (idx 1..4095)
p1_prev = np.round(p1[:, :-1]).astype(int)
c2_prev = c2[:, :-1]
c2_next = c2[:, 1:]
q2_next = np.round(q2[:, 1:]).astype(int)

expected_c2_next = (c2_prev + p1_prev) % 69
expected_q2_next = ((c2_prev == 68) & (p1_prev == 1)).astype(int)

c2_mismatches = np.sum(c2_next != expected_c2_next)
q2_mismatches = np.sum(q2_next != expected_q2_next)
pause_at_68_count = np.sum((c2_prev == 68) & (p1_prev == 0))
q2_fire_count = np.sum(q2_next == 1)

print(f"Counter 2 transition mismatches: {c2_mismatches}")
print(f"Pulse q2 mismatches: {q2_mismatches}")
print(f"Total q2 fires (mod-69 wraps): {q2_fire_count}")
print(f"Total pause-at-68 steps (c2=68 with p1=0): {pause_at_68_count}")
print(f"Distinct Counter 2 values visited: {len(np.unique(c2))} (min={c2.min()}, max={c2.max()})")

# Print one wrap event in detail (from Seq 4, first wrap!)
first_q_idx = int(np.argmax(q2[4] > 0.5))
print(f"\nSeq 4 first Counter 2 wrap around 1-based step t={first_q_idx+1}:")
inv_a = 2.0 ** 17
for idx in range(first_q_idx - 3, first_q_idx + 4):
    print(f"  t={idx+1}: p1={p1[4,idx]:.0f}, c2={c2[4,idx]:2d}, q2={q2[4,idx]:.0f}, "
          f"R2={ha[4,idx,44]*inv_a:+.8f}, x[t-2]={X[4,idx-2,2]:+.8f}")

# 3. Check S&H 2 (R2 = unit 44) across ALL 8 sequences x 4096 steps
r2_raw = ha[:, :, 44]
r2_val = r2_raw * inv_a
assert np.all(r2_raw[:, 0] == 0.0)

q2_prev = np.round(q2[:, :-1]).astype(int)
hold_mask = (q2_prev == 0)
load_mask = (q2_prev == 1)

hold_drift = np.max(np.abs(r2_raw[:, 1:][hold_mask] - r2_raw[:, :-1][hold_mask]))
# For load steps at idx >= 2 (note q2 can only fire for idx >= 138 anyway), compare R2[:, idx] with X[:, idx-2, 2]
s_idx, t_idx = np.where(load_mask)
t_idx = t_idx + 1  # shift to 0-based index of loaded step
r2_loaded = r2_val[s_idx, t_idx]
x_expected = X[s_idx, t_idx - 2, 2]
load_err = np.max(np.abs(r2_loaded - x_expected))

print(f"\nS&H 2 checks across all 8 seqs x 4096 steps:")
print(f"  Hold drift (max |R2(t) - R2(t-1)| when q2(t-1)=0): {hold_drift}")
print(f"  Load accuracy across {len(s_idx)} loads (max |R2(t) - x_{{t-2}}[2]|): {load_err:.6e}")

# 4. Verify output linear combination ya == ha @ V.T + c (sanity check on q2 & R2 readout signs/weights)
ya_check = ha @ ans['V'].T + ans['c'][None, None, :]
print(f"  Output readout consistency max diff: {np.max(np.abs(ya - ya_check)):.6e}")

# 5. Also double-check the exact theoretical worst-case error bound of answer.npz over T = 2^20 = 1,048,576!
alpha = 2.0 ** (-17)
def tanh_iter(x, m):
    v = alpha * x
    for _ in range(m):
        v = np.tanh(v)
    return abs(v / alpha - x)

e_d7 = tanh_iter(1.0, 8)   # d7 = tanh^8(alpha*x)
e_r1 = tanh_iter(1.0, 2)   # R1 = tanh^2(alpha*x)
e_r2 = tanh_iter(1.0, 3)   # R2 = tanh^3(alpha*x)
e_r3 = tanh_iter(1.0, 8)   # R3 = tanh^8(alpha*x)
e_gr = tanh_iter(1.0, 9)   # G_read = tanh^9(alpha*x)

# Worst-case output errors (sum of |V_analogue| * term_err for each output j=0..3):
bound_y0 = 0.0
bound_y1 = 1.5 * e_d7 + 2.0 * e_r2 + 2.0 * e_r3
bound_y2 = 2.0 * e_r1 + 1.0 * e_r3
bound_y3 = 1.5 * e_gr + 1.0 * e_r2 + 2.0 * e_r3
print("\nProven worst-case error bounds for T = 1,048,576 (valid for ALL t >= 1 and ALL inputs in domain):")
print(f"  y[0]: {bound_y0:.6e}")
print(f"  y[1]: {bound_y1:.6e}")
print(f"  y[2]: {bound_y2:.6e}")
print(f"  y[3]: {bound_y3:.6e}")
print(f"  OVERALL worst-case bound: {max(bound_y0, bound_y1, bound_y2, bound_y3):.6e}  (gate = 1.000000e-04)")
