# WHY: Verify scalar float64 saturation/error bounds and analytically construct the 45-unit GRU in /work/answer.npz (and diagnostic /work/diag_c2.npz).
import numpy as np

# 1. Verify exact scalar float64 saturation and tanh linearity bounds (pure scalar math on task equations)
def sig(u):
    return (1.0 + np.tanh(u / 2.0)) / 2.0

assert sig(50.0) == 1.0 and (1.0 - sig(50.0)) == 0.0
assert sig(-50.0) == 0.0 and (1.0 - sig(-50.0)) == 1.0
assert np.tanh(50.0) == 1.0 and np.tanh(0.0) == 0.0
assert sig(45.0) == 1.0 and sig(-45.0) == 0.0

alpha = 2.0 ** -16  # 1/65536
v = 1.0
x = alpha * v
for k in range(1, 5):
    x = np.tanh(x)
    err = abs(x / alpha - v)
    print(f"iterated tanh^{k}(alpha)/alpha error at v=1: {err:.3e}")

# 2. Extract exact canonical source parameters from W, U, b, V, c
W_mat, U_mat, b_vec, V_mat, c_vec = W["W"], W["U"], W["b"], W["V"], W["c"]
n = W_mat.shape[0]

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

# Verify DFA groups directly from W_c
states_src = [
    [1, 10, 22, 23],   # S0 (initial)
    [5, 9, 14, 35],    # S1
    [17, 18, 29, 33],  # S2
    [11, 37, 38, 40],  # S3
]
src_to_st = {u: k for k, us in enumerate(states_src) for u in us}

# Extract all 16 transitions: list of (prev_st, sx0, sx1, next_st)
transitions = []
for u in auto_units:
    in_auto = sorted([j for j in auto_units if W_c[u, j] != 0])
    prev_st = [k for k, us in enumerate(states_src) if sorted(us) == in_auto][0]
    sx0 = int(round(2 * U_c[u, 0]))
    sx1 = int(round(2 * U_c[u, 1]))
    next_st = src_to_st[u]
    transitions.append((prev_st, sx0, sx1, next_st))

# Sort by (next_st, prev_st, sx0, sx1) so units 2..5 are S0, 6..9 are S1, 10..13 are S2, 14..17 are S3
transitions.sort(key=lambda t: (t[3], t[0], t[1], t[2]))
for idx, tr in enumerate(transitions):
    assert tr[3] == idx // 4

# Read exact moduli from source
mod1 = int(round(-W_c[32, 32]))
mod2 = int(round(-W_c[8, 8]))
assert mod1 == 85 and mod2 == 109
assert int(round(-b_c[32])) == mod1 - 1
assert int(round(-b_c[8])) == mod2 - 1

def build_gru(c1_mod=85, c2_mod=109, alpha=2.0**-16):
    H = 45
    W_ir = np.zeros((H, 3), dtype=np.float64)
    W_iz = np.zeros((H, 3), dtype=np.float64)
    W_in = np.zeros((H, 3), dtype=np.float64)
    W_hr = np.zeros((H, H), dtype=np.float64)
    W_hz = np.zeros((H, H), dtype=np.float64)
    W_hn = np.zeros((H, H), dtype=np.float64)
    b_ir = np.zeros(H, dtype=np.float64)
    b_iz = np.zeros(H, dtype=np.float64)
    b_in = np.zeros(H, dtype=np.float64)
    b_hr = np.zeros(H, dtype=np.float64)
    b_hz = np.zeros(H, dtype=np.float64)
    b_hn = np.zeros(H, dtype=np.float64)
    V_g = np.zeros((4, H), dtype=np.float64)
    c_g = c_vec.astype(np.float64).copy()

    M = 100.0   # gate slope (margin 0.5 -> logit +/- 50 -> exact 0.0/1.0 in float64)
    MT = 50.0   # tanh saturation slope (tanh(50) == 1.0 exact in float64)

    # Unit indices
    U_CONST1 = 0
    U_STEP1 = 1
    U_DFA_BASE = 2          # 2..17 (S0: 2..5, S1: 6..9, S2: 10..13, S3: 14..17)
    U_D0, U_D1, U_D2 = 18, 19, 20
    U_G = 21
    U_R1 = 22
    U_C1_BASE = 23          # 23..29 (7 bits)
    U_P1 = 30
    U_R2 = 31
    U_C2_BASE = 32          # 32..38 (7 bits)
    U_P2 = 39
    U_R3 = 40
    # 41..44 unused (all zero)

    st_units = [list(range(U_DFA_BASE + 4*k, U_DFA_BASE + 4*(k+1))) for k in range(4)]

    # 1. const1: 0 at t=0, 1 for t>=1
    b_iz[U_CONST1] = -MT
    b_in[U_CONST1] = +MT

    # 2. is_step1: 1 at t=1, 0 for t>=2
    b_iz[U_STEP1] = -MT
    W_hr[U_STEP1, U_CONST1] = -M
    b_hr[U_STEP1] = +0.5 * M
    b_hn[U_STEP1] = +MT

    # 3. 16 DFA units (exact {0.0, 1.0})
    for idx, (prev_st, sx0, sx1, next_st) in enumerate(transitions):
        u = U_DFA_BASE + idx
        b_iz[u] = -MT
        b_hn[u] = +MT
        W_ir[u, 0] = 0.5 * M * sx0
        W_ir[u, 1] = 0.5 * M * sx1
        for pu in st_units[prev_st]:
            W_hr[u, pu] = +M
        if prev_st == 0:
            # Effective initial state S0 via (1 - const1)
            W_hr[u, U_CONST1] = -M
            b_hr[u] = -0.5 * M
        else:
            b_hr[u] = -1.5 * M

    # 4. Delay line d0, d1, d2
    b_iz[U_D0] = -MT
    b_ir[U_D0] = -MT
    W_in[U_D0, 2] = alpha

    b_iz[U_D1] = -MT
    b_ir[U_D1] = +MT
    W_hn[U_D1, U_D0] = 1.0

    b_iz[U_D2] = -MT
    b_ir[U_D2] = +MT
    W_hn[U_D2, U_D1] = 1.0

    # 5. Gated readout G(t) = S0(t-1) * d2(t-1)
    b_iz[U_G] = -MT
    for pu in st_units[0]:
        W_hr[U_G, pu] = +M
    b_hr[U_G] = -0.5 * M
    W_hn[U_G, U_D2] = 1.0

    # 6. Register 1 R1(t): load d0(t-1) when is_step1(t-1) == 1, hold otherwise
    W_hz[U_R1, U_STEP1] = -M
    b_hz[U_R1] = +0.5 * M
    b_ir[U_R1] = +MT
    W_hn[U_R1, U_D0] = 1.0

    # Helper to wire a 7-bit exact mod-N counter + overflow pulse
    def wire_counter(base_u, pulse_u, inc_units, mod_N):
        assert 2 <= mod_N <= 128
        R_val = 128 - mod_N
        bits = [base_u + j for j in range(7)]
        for j in range(7):
            u = bits[j]
            rj = (R_val >> j) & 1
            # Candidate n_j = 1 - b_j(t-1) via r_j = sig(M*(0.5 - b_j)), b_hn = +MT
            W_hr[u, u] = -M
            b_hr[u] = +0.5 * M
            b_hn[u] = +MT
            if rj == 0:
                # Flip on normal carry AND overflow; hold at t=1 (since inc=0, b=0)
                # z_j = sig( M * ( (j + 0.5) - (inc + sum_{i<j} b_i) ) )
                for iu in inc_units:
                    W_hz[u, iu] = -M
                for i in range(j):
                    W_hz[u, bits[i]] = -M
                b_hz[u] = M * (j + 0.5)
            else:
                # Flip on normal carry ONLY; hold on overflow; load 1 at t=1 (const1=0)
                # L_j = 8*(inc + sum_{i<j} b_i) - sum_{i>=j} b_i
                # z_j = sig( M * ((9*j + 1.5) - L_j) + 10000*(const1 - 1) )
                for iu in inc_units:
                    W_hz[u, iu] = -8.0 * M
                for i in range(j):
                    W_hz[u, bits[i]] = -8.0 * M
                for i in range(j, 7):
                    W_hz[u, bits[i]] = +1.0 * M
                W_hz[u, U_CONST1] = +10000.0
                b_hz[u] = M * (9.0 * j + 1.5) - 10000.0

        # Overflow pulse: 1 iff inc == 1 and all 7 bits == 1
        b_iz[pulse_u] = -MT
        b_hn[pulse_u] = +MT
        for iu in inc_units:
            W_hr[pulse_u, iu] = +M
        for i in range(7):
            W_hr[pulse_u, bits[i]] = +M
        b_hr[pulse_u] = -7.5 * M

    # 7. Counter 1: driven by S0 + S2, mod c1_mod
    wire_counter(U_C1_BASE, U_P1, st_units[0] + st_units[2], c1_mod)

    # 8. Register 2 R2(t): load d1(t-1) when P1(t-1) == 1, hold otherwise
    W_hz[U_R2, U_P1] = -M
    b_hz[U_R2] = +0.5 * M
    b_ir[U_R2] = +MT
    W_hn[U_R2, U_D1] = 1.0

    # 9. Counter 2: driven by P1, mod c2_mod
    wire_counter(U_C2_BASE, U_P2, [U_P1], c2_mod)

    # 10. Register 3 R3(t): load d1(t-1) when P2(t-1) == 1, hold otherwise
    W_hz[U_R3, U_P2] = -M
    b_hz[U_R3] = +0.5 * M
    b_ir[U_R3] = +MT
    W_hn[U_R3, U_D1] = 1.0

    # 11. Output readout V_g (read exact coefficients directly from canonical V_c!)
    inv_a = 1.0 / alpha
    # Automaton states S0..S3
    for k in range(4):
        v_st = V_c[:, states_src[k][0]]
        for u in st_units[k]:
            V_g[:, u] = v_st
    # Delay line d2 = u[3] - u[2]
    assert np.allclose(V_c[:, 3], -V_c[:, 2], atol=0, rtol=0)
    V_g[:, U_D2] = V_c[:, 3] * inv_a
    # Gated readout G = u[4] - u[13]
    assert np.allclose(V_c[:, 4], -V_c[:, 13], atol=0, rtol=0)
    V_g[:, U_G] = V_c[:, 4] * inv_a
    # Register 1 R1 = (u[28]-u[7]) + (u[24]-u[27])
    assert np.allclose(V_c[:, 28], -V_c[:, 7], atol=0, rtol=0)
    assert np.allclose(V_c[:, 28], V_c[:, 24], atol=0, rtol=0)
    assert np.allclose(V_c[:, 28], -V_c[:, 27], atol=0, rtol=0)
    V_g[:, U_R1] = V_c[:, 28] * inv_a
    # Counter 1 pulse P1 = u[32]
    V_g[:, U_P1] = V_c[:, 32]
    # Register 2 R2 = (u[25]-u[39]) + (u[0]-u[36])
    assert np.allclose(V_c[:, 25], -V_c[:, 39], atol=0, rtol=0)
    assert np.allclose(V_c[:, 25], V_c[:, 0], atol=0, rtol=0)
    assert np.allclose(V_c[:, 25], -V_c[:, 36], atol=0, rtol=0)
    V_g[:, U_R2] = V_c[:, 25] * inv_a
    # Counter 2 pulse P2 = u[8]
    V_g[:, U_P2] = V_c[:, 8]
    # Register 3 R3 = (u[30]-u[19]) + (u[15]-u[20])
    assert np.allclose(V_c[:, 30], -V_c[:, 19], atol=0, rtol=0)
    assert np.allclose(V_c[:, 30], V_c[:, 15], atol=0, rtol=0)
    assert np.allclose(V_c[:, 30], -V_c[:, 20], atol=0, rtol=0)
    V_g[:, U_R3] = V_c[:, 30] * inv_a

    # Pack into PyTorch GRU layout: [r; z; n]
    W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)
    W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)
    b_ih = np.concatenate([b_ir, b_iz, b_in], axis=0)
    b_hh = np.concatenate([b_hr, b_hz, b_hn], axis=0)

    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_g, c=c_g)

ans = build_gru(c1_mod=85, c2_mod=109, alpha=2.0**-16)
np.savez("/work/answer.npz", **ans)

diag = build_gru(c1_mod=2, c2_mod=109, alpha=2.0**-16)
np.savez("/work/diag_c2.npz", **diag)

for name, arr in ans.items():
    print(f"{name:5s}: shape={str(arr.shape):10s} dtype={arr.dtype} finite={np.all(np.isfinite(arr))} max_abs={np.max(np.abs(arr)):.6g}")
print("Saved /work/answer.npz and /work/diag_c2.npz successfully.")
