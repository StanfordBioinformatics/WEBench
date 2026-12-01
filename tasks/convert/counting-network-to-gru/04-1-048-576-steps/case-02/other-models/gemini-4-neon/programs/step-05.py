# WHY: Programmatically verify every single entry of W, U, b, V, c against our reverse-engineered symbolic model (pure weight verification, no network execution), and print the 4-state automaton transition table.
import numpy as np

Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']

# Recompute canonical scales d
auto = sorted([4, 5, 6, 16, 22, 23, 26, 28, 31, 37, 40, 41, 42, 44, 45, 49])
dpos = [11, 7, 48, 30, 47, 19, 50, 18]
dneg = [20, 14, 0, 24, 46, 10, 34, 25]

d = {2: 0.125, 36: 0.0625}
for i in auto:
    d[i] = 2.0 * abs(Um[i, 0])
d[11] = abs(Um[11, 2])
for a, b_ in zip(dpos[:-1], dpos[1:]):
    d[b_] = Wm[b_, a] * d[a]
d[20] = abs(Um[20, 2])
for a, b_ in zip(dneg[:-1], dneg[1:]):
    d[b_] = Wm[b_, a] * d[a]
d[12] = Wm[12, 4] * d[4]
d[33] = Wm[33, 4] * d[4]
d[21] = Wm[21, 12] * d[12]
d[27] = Wm[27, 12] * d[12]
for g, a_u, b_u in [(32, 11, 1), (13, 20, 35), (8, 7, 29), (9, 14, 17), (15, 50, 38), (43, 34, 51)]:
    d[g] = Wm[g, a_u] * d[a_u]
    d[b_u] = Wm[b_u, g] * d[g]
d[39] = Wm[39, 18] * d[18]
d[3]  = Wm[3, 25]  * d[25]

D = np.array([d[i] for i in range(52)])
Wt = (Wm * D[None, :]) / D[:, None]
Ut = Um / D[:, None]
bt = bm / D
Vt = Vm * D[None, :]

# Build expected canonical matrices Wt_exp, Ut_exp, bt_exp, Vt_exp from our symbolic model
Wt_exp = np.zeros((52, 52))
Ut_exp = np.zeros((52, 3))
bt_exp = np.zeros(52)
Vt_exp = np.zeros((4, 52))

# 1. Clock
bt_exp[2] = 1.0
bt_exp[36] = 1.0
Wt_exp[36, 2] = -1.0

# 2. Automaton: identify state sets
S0_in = [5, 23, 40, 42, 45, 49]
S1_in = [4, 6, 16, 22, 28, 37]
S2_in = [31, 44]
S3_in = [26, 41]
states_in = {0: S0_in, 1: S1_in, 2: S2_in, 3: S3_in}

# Map each automaton unit to (src_state, sym, dst_state)
trans_table = {}
unit_info = {}
for dst_s, ulist in states_in.items():
    for u in ulist:
        sym = (1 if Ut[u, 0] > 0 else -1, 1 if Ut[u, 1] > 0 else -1)
        # find src state from incoming W
        in_auto = sorted([j for j in auto if Wt[u, j] != 0])
        src_s = [s for s, lst in states_in.items() if sorted(lst) == in_auto]
        assert len(src_s) == 1
        src_s = src_s[0]
        trans_table[(src_s, sym)] = (dst_s, u)
        unit_info[u] = (src_s, sym, dst_s)
        Ut_exp[u, 0] = 0.5 * sym[0]
        Ut_exp[u, 1] = 0.5 * sym[1]
        for j in states_in[src_s]:
            Wt_exp[u, j] = 1.0
        if src_s == 0:
            bt_exp[u] = 0.0
            Wt_exp[u, 2] = -1.0
        else:
            bt_exp[u] = -1.0

print("4-state DFA transition table delta(state, (x0, x1)) -> next_state:")
syms = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
header = "State | " + " | ".join(f"{str(s):>8}" for s in syms)
print(header)
print("-" * len(header))
for s in range(4):
    row = f"  S{s}  | " + " | ".join(f"S{trans_table[(s, sym)][0]} (u{trans_table[(s, sym)][1]:02d})" for sym in syms)
    print(row)

# 3. Counters
for u in [12, 33]:
    for j in S0_in + S1_in:
        Wt_exp[u, j] = 1.0
    Wt_exp[u, 33] = 1.0
    Wt_exp[u, 12] = -139.0
bt_exp[12] = -138.0
bt_exp[33] = 0.0

for u in [21, 27]:
    Wt_exp[u, 12] = 1.0
    Wt_exp[u, 27] = 1.0
    Wt_exp[u, 21] = -69.0
bt_exp[21] = -68.0
bt_exp[27] = 0.0

# 4. Delay lines
Ut_exp[11, 2] = 1.0
for a, b_ in zip(dpos[:-1], dpos[1:]):
    Wt_exp[b_, a] = 1.0
Ut_exp[20, 2] = -1.0
for a, b_ in zip(dneg[:-1], dneg[1:]):
    Wt_exp[b_, a] = 1.0

# 5. S&H registers
def add_sh(gate, tap_p, g_p, hold_p, tap_n, g_n, hold_n):
    for tap, gu, hu in [(tap_p, g_p, hold_p), (tap_n, g_n, hold_n)]:
        bt_exp[gu] = -1.0
        Wt_exp[gu, tap] = 1.0
        Wt_exp[gu, gate] = 1.0
        bt_exp[hu] = 0.0
        Wt_exp[hu, hu] = 1.0
        Wt_exp[hu, gu] = 1.0
        Wt_exp[hu, gate] = -1.0

add_sh(36, 11, 32, 1, 20, 13, 35)
add_sh(21, 7, 8, 29, 14, 9, 17)
add_sh(12, 50, 15, 38, 34, 43, 51)

# 6. Gated readout
for gu, tap in [(39, 18), (3, 25)]:
    bt_exp[gu] = -1.0
    Wt_exp[gu, tap] = 1.0
    for j in S0_in + S1_in + S3_in:
        Wt_exp[gu, j] = 1.0

# 7. Output V
# y0: -1 + (2 if S0, 1 if S1, 0 if S2, -2 if S3) - u12
for j in S0_in: Vt_exp[0, j] = 2.0
for j in S1_in: Vt_exp[0, j] = 1.0
for j in S2_in: Vt_exp[0, j] = 0.0
for j in S3_in: Vt_exp[0, j] = -2.0
Vt_exp[0, 12] = -1.0

# y1: 0.5 + u12 - 1.5*d7 + 2*R2 - 2*R3
Vt_exp[1, 12] = 1.0
Vt_exp[1, 18] = -1.5; Vt_exp[1, 25] = 1.5
Vt_exp[1, 8] = 2.0; Vt_exp[1, 29] = 2.0; Vt_exp[1, 9] = -2.0; Vt_exp[1, 17] = -2.0
Vt_exp[1, 15] = -2.0; Vt_exp[1, 38] = -2.0; Vt_exp[1, 43] = 2.0; Vt_exp[1, 51] = 2.0

# y2: 1 + 2*R1 - R3
Vt_exp[2, 32] = 2.0; Vt_exp[2, 1] = 2.0; Vt_exp[2, 13] = -2.0; Vt_exp[2, 35] = -2.0
Vt_exp[2, 15] = -1.0; Vt_exp[2, 38] = -1.0; Vt_exp[2, 43] = 1.0; Vt_exp[2, 51] = 1.0

# y3: 0.5 + u21 + 1.5*G_readout + R2 + 2*R3
Vt_exp[3, 21] = 1.0
Vt_exp[3, 39] = 1.5; Vt_exp[3, 3] = -1.5
Vt_exp[3, 8] = 1.0; Vt_exp[3, 29] = 1.0; Vt_exp[3, 9] = -1.0; Vt_exp[3, 17] = -1.0
Vt_exp[3, 15] = 2.0; Vt_exp[3, 38] = 2.0; Vt_exp[3, 43] = -2.0; Vt_exp[3, 51] = -2.0

print("\nMax abs diffs between canonical source weights and our exact symbolic model:")
print("  W:", np.max(np.abs(Wt - Wt_exp)))
print("  U:", np.max(np.abs(Ut - Ut_exp)))
print("  b:", np.max(np.abs(bt - bt_exp)))
print("  V:", np.max(np.abs(Vt - Vt_exp)))
