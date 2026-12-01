# WHY: Extract and verify the exact 4-state DFA transition table, confirm state-only outputs/coupling, and verify all 4 output equations in canonical form.
import numpy as np
from fractions import Fraction

W_mat, U_mat, b_vec, V_mat, c_vec = W["W"], W["U"], W["b"], W["V"], W["c"]
n = W_mat.shape[0]

# Exact scales from previous step
s = np.ones(n)
s[12] = 1/16; s[21] = 0.5
s[34] = 4; s[26] = 8; s[6] = 2; s[31] = 4; s[3] = 8; s[2] = 4
auto_units = [1, 5, 9, 10, 11, 14, 17, 18, 22, 23, 29, 33, 35, 37, 38, 40]
for i in auto_units:
    s[i] = 2 * abs(U_mat[i, 0])
s[32] = 8; s[41] = 8; s[8] = 4; s[16] = 4
s[7] = 0.25; s[28] = 2; s[27] = 1; s[24] = 16
s[25] = 8; s[39] = 8; s[0] = 0.5; s[36] = 4
s[19] = 16; s[30] = 16; s[20] = 1; s[15] = 0.25
s[13] = 0.5; s[4] = 0.5

W_c = (W_mat * s[None, :]) / s[:, None]
U_c = U_mat / s[:, None]
b_c = b_vec / s
V_c = V_mat * s[None, :]

# Verify exact rescaling identity
assert np.allclose((W_c * s[:, None]) / s[None, :], W_mat, atol=0, rtol=0)
assert np.allclose(U_c * s[:, None], U_mat, atol=0, rtol=0)
assert np.allclose(b_c * s, b_vec, atol=0, rtol=0)
assert np.allclose(V_c / s[None, :], V_mat, atol=0, rtol=0)
print("Exact rescaling verified with zero floating-point error!")

# Partition automaton units into 4 states based on which units they feed identically
states = {
    "S0": [1, 10, 22, 23],
    "S1": [5, 9, 14, 35],
    "S2": [17, 18, 29, 33],
    "S3": [11, 37, 38, 40],
}
unit_to_state = {u: st for st, us in states.items() for u in us}

# Verify that within each state, all 4 units have identical columns in W_c and V_c!
for st, us in states.items():
    for u in us[1:]:
        assert np.array_equal(W_c[:, u], W_c[:, us[0]]), f"W_c col mismatch in {st}: {u} vs {us[0]}"
        assert np.array_equal(V_c[:, u], V_c[:, us[0]]), f"V_c col mismatch in {st}: {u} vs {us[0]}"
print("Verified: all 4 units in each state S0..S3 have IDENTICAL outgoing W_c and V_c columns!")

# Extract DFA transition table: (prev_state, (x0, x1)) -> next_state
print("\nDFA transition table (prev_state, (x0, x1)) -> next_state [via unit]:")
trans = {}
for u in auto_units:
    # Find incoming automaton units
    in_auto = sorted([j for j in auto_units if W_c[u, j] != 0])
    # Identify which prev_state this is
    prev_st = None
    for st, us in states.items():
        if in_auto == sorted(us):
            prev_st = st
            break
    assert prev_st is not None, f"Unit {u} incoming {in_auto} doesn't match a state"
    # Verify all incoming weights from prev_st are 1
    assert all(W_c[u, j] == 1.0 for j in in_auto)
    # Check u[12] and b_c
    has_u12 = W_c[u, 12]
    if prev_st == "S0":
        assert has_u12 == -1.0 and b_c[u] == 0.0
    else:
        assert has_u12 == 0.0 and b_c[u] == -1.0
    # Input signs
    sx0 = int(round(2 * U_c[u, 0]))
    sx1 = int(round(2 * U_c[u, 1]))
    assert sx0 in (-1, 1) and sx1 in (-1, 1) and U_c[u, 2] == 0.0
    next_st = unit_to_state[u]
    key = (prev_st, (sx0, sx1))
    assert key not in trans, f"Duplicate transition {key}"
    trans[key] = (next_st, u)

assert len(trans) == 16
for prev_st in ["S0", "S1", "S2", "S3"]:
    row = []
    for sym in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
        nxt, u = trans[(prev_st, sym)]
        row.append(f"{sym}->{nxt}(u{u:02d})")
    print(f"  {prev_st}: " + "  ".join(row))

# Check initial state at t=0: at t=1, u[12](0)=0, all prev states=0.
# Only units with b_c == 0 (i.e. prev_st == S0) have pre-activation = 0.5*(sx0*x0 + sx1*x1),
# which equals 1 for matching (x0, x1) and <= 0 otherwise!
# Units with b_c == -1 have pre-activation <= 1 - 1 = 0!
print("\nInitial state at t=0 (effective): S0 (since prev_st==S0 units use -u[12] with b=0 instead of b=-1).")

# Check V_c for every state and every non-automaton unit
print("\nExact output equations y[j] = c[j] + sum V_c[j, i] * u[i]:")
print("c =", [str(Fraction(x).limit_denominator(1024)) for x in c_vec])
for j in range(4):
    terms = []
    for st, us in states.items():
        v = V_c[j, us[0]]
        if v != 0:
            terms.append(f"{Fraction(v).limit_denominator(1024)}*{st}")
    for i in range(n):
        if i in auto_units:
            continue
        v = V_c[j, i]
        if v != 0:
            terms.append(f"{Fraction(v).limit_denominator(1024)}*u[{i}]")
    print(f"  y[{j}] = {Fraction(c_vec[j]).limit_denominator(1024)} + " + " + ".join(terms))

# Check Counter 1 incoming edges
c1_in = [i for i in range(n) if W_c[41, i] != 0]
c1_in_auto = sorted([i for i in c1_in if i in auto_units])
assert c1_in_auto == sorted(states["S0"] + states["S2"])
assert all(W_c[41, i] == 1.0 for i in c1_in_auto)
assert np.array_equal(W_c[32], W_c[41])
print("\nVerified Counter 1: driven by S0 + S2, mod 85 (b[32]=-84, W[.,32]=-85).")

# Check Counter 2 incoming edges
assert np.array_equal(W_c[8], W_c[16])
c2_in = [(i, W_c[8, i]) for i in range(n) if W_c[8, i] != 0]
print("Verified Counter 2 incoming:", c2_in, "b[8]=", b_c[8], "b[16]=", b_c[16])

# Check Gated Readout incoming edges
for u_id in [4, 13]:
    g_in = [(i, W_c[u_id, i]) for i in range(n) if W_c[u_id, i] != 0]
    print(f"Gated readout u[{u_id}] incoming:", g_in, "b=", b_c[u_id])
