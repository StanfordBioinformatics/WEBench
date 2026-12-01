# WHY: Check float64 saturation exactness and tanh distortion bounds, build /work/answer.npz (M1=139, M2=69) and /work/diag_mod.npz (M1=5, M2=7) from the same analytic constructor, and verify weight schemas and bounds.
import numpy as np

def sig(u):
    return (1.0 + np.tanh(u / 2.0)) / 2.0

# 1. Numerical check of float64 saturation and tanh chain error (pure scalar equations, no network execution)
print("Saturation checks in float64:")
for u in [40.0, 50.0, 100.0]:
    print(f"  sig(+{u})={sig(u)!r}, 1-sig(+{u})={1.0-sig(u)!r}, sig(-{u})={sig(-u)!r}, tanh(+{u})={np.tanh(u)!r}")

print("\ntanh^9(alpha*x)/alpha - x worst-case error at x=1:")
for exp in [14, 15, 16, 17, 18]:
    alpha = 2.0 ** (-exp)
    v = alpha * 1.0
    for _ in range(9):
        v = np.tanh(v)
    err = abs(v / alpha - 1.0)
    print(f"  alpha=2^-{exp}: err={err:.3e}, max |V_analogue|={2.0/alpha:.1f}")

# 2. Construct the GRU analytically from the source weights (pure weight transformation)
def build_gru_from_source(W_dict, M1=139, M2=69, alpha=2.0**(-17), gain=200.0):
    Wm, Um, bm, Vm, cm = W_dict['W'], W_dict['U'], W_dict['b'], W_dict['V'], W_dict['c']

    # Recover automaton structure from source weights
    auto = sorted([4, 5, 6, 16, 22, 23, 26, 28, 31, 37, 40, 41, 42, 44, 45, 49])
    d = {2: 0.125, 36: 0.0625}
    for i in auto:
        d[i] = 2.0 * abs(Um[i, 0])
    S0_in = [5, 23, 40, 42, 45, 49]
    S1_in = [4, 6, 16, 22, 28, 37]
    S2_in = [31, 44]
    S3_in = [26, 41]
    states_in = {0: S0_in, 1: S1_in, 2: S2_in, 3: S3_in}

    H = 51
    W_ir = np.zeros((H, 3), dtype=np.float64)
    W_hr = np.zeros((H, H), dtype=np.float64)
    b_ir = np.zeros(H, dtype=np.float64)
    b_hr = np.zeros(H, dtype=np.float64)

    W_iz = np.zeros((H, 3), dtype=np.float64)
    W_hz = np.zeros((H, H), dtype=np.float64)
    b_iz = np.zeros(H, dtype=np.float64)
    b_hz = np.zeros(H, dtype=np.float64)

    W_in = np.zeros((H, 3), dtype=np.float64)
    W_hn = np.zeros((H, H), dtype=np.float64)
    b_in = np.zeros(H, dtype=np.float64)
    b_hn = np.zeros(H, dtype=np.float64)

    V_out = np.zeros((4, H), dtype=np.float64)
    c_out = cm.astype(np.float64).copy()

    # Unit indices
    IDX_C1 = 0
    IDX_E1 = 1
    AUTO_START = 2  # 2..17
    src_to_gru_auto = {u: AUTO_START + idx for idx, u in enumerate(auto)}
    CNT1_BITS = list(range(18, 26))  # 8 bits (LSB..MSB)
    IDX_P1 = 26
    CNT2_BITS = list(range(27, 34))  # 7 bits (LSB..MSB)
    IDX_Q2 = 34
    DELAY = list(range(35, 43))      # 8 taps d0..d7
    IDX_R1 = 43
    IDX_R2 = 44
    IDX_R3 = 45
    IDX_GR = 46
    # 47..50 unused (all zeros)

    # --- A. Clock ---
    # c_1: z=0 always, n=tanh(+100)=+1.0 -> 0 at t=0, 1 for t>=1
    b_iz[IDX_C1] = -100.0
    b_in[IDX_C1] = 100.0

    # e_1: z=0 always, r=1 always, n=tanh(100 - 100*c_1(t-1)) -> 1 at t=1, 0 for t>=2
    b_iz[IDX_E1] = -100.0
    b_ir[IDX_E1] = 100.0
    b_in[IDX_E1] = 100.0
    W_hn[IDX_E1, IDX_C1] = -100.0

    # --- B. Automaton (16 exact {0,1} transition units) ---
    # For each unit: z=0, n = tanh(r * 100), r = sig(gain * (P_u - 0.5))
    for u in auto:
        g = src_to_gru_auto[u]
        b_iz[g] = -100.0
        b_hn[g] = 100.0
        # Read canonical weights directly from source
        u0 = Um[u, 0] / d[u]  # +-0.5
        u1 = Um[u, 1] / d[u]  # +-0.5
        bu = bm[u] / d[u]     # 0.0 (from S0) or -1.0 (from S1/S2/S3)
        W_ir[g, 0] = gain * u0
        W_ir[g, 1] = gain * u1
        b_ir[g] = gain * (bu - 0.5)
        # Incoming automaton edges
        for j in auto:
            w_t = Wm[u, j] * d[j] / d[u]
            if w_t != 0:
                W_hr[g, src_to_gru_auto[j]] = gain * w_t
        # Incoming clock edge (for S0 units, W_t[u, 2] = -1)
        w_c = Wm[u, 2] * d[2] / d[u]
        if w_c != 0:
            W_hr[g, IDX_C1] = gain * w_c

    # --- C. Mod-M binary counter builder ---
    def add_counter(bit_idxs, pulse_idx, M, inc_idxs):
        k = len(bit_idxs)
        assert 1 <= M <= (1 << k)
        S = (1 << k) - M
        # Each bit j (0=LSB .. k-1=MSB)
        for j, idx in enumerate(bit_idxs):
            sj = 1 if ((S >> j) & 1) else -1
            # z_t = sig(-gain * F_j), where:
            # F_j = inc + 0.5 * sum_{m<j} b_m - (j+1)*c_1 + (j+1)/2
            for inc_i in inc_idxs:
                W_hz[idx, inc_i] = -gain * 1.0
            for m in range(j):
                W_hz[idx, bit_idxs[m]] = -gain * 0.5
            W_hz[idx, IDX_C1] = gain * (j + 1)
            b_hz[idx] = -gain * (j + 1) / 2.0

            if sj == -1:
                # r=1 always, n = tanh(-50 - 100*h)
                b_ir[idx] = 100.0
                b_in[idx] = -50.0
                W_hn[idx, idx] = -100.0
            else:
                # r = sig(100 * (k - 1 - sum_m b_m)): 0 iff all_ones, else 1
                b_hr[idx] = 100.0 * (k - 1)
                for m in range(k):
                    W_hr[idx, bit_idxs[m]] = -100.0
                b_in[idx] = 50.0
                W_hn[idx, idx] = -100.0

        # Pulse unit: exact {0,1} via z=0, n=tanh(r*100), r=sig(gain * P)
        # P = inc + 0.5 * sum_m b_m - (k/2 + 0.5)
        b_iz[pulse_idx] = -100.0
        b_hn[pulse_idx] = 100.0
        for inc_i in inc_idxs:
            W_hr[pulse_idx, inc_i] = gain * 1.0
        for m in range(k):
            W_hr[pulse_idx, bit_idxs[m]] = gain * 0.5
        b_hr[pulse_idx] = -gain * (k / 2.0 + 0.5)

    # Counter 1: driven by S0_in + S1_in
    inc1_idxs = [src_to_gru_auto[u] for u in (S0_in + S1_in)]
    add_counter(CNT1_BITS, IDX_P1, M1, inc1_idxs)

    # Counter 2: driven by p_{t-1}
    add_counter(CNT2_BITS, IDX_Q2, M2, [IDX_P1])

    # --- D. Signed Delay Line (8 taps) ---
    # d0: z=0, n = tanh(alpha * x_t[2])
    b_iz[DELAY[0]] = -100.0
    W_in[DELAY[0], 2] = alpha
    # d1..d7: z=0, r=1, n = tanh(d_{m-1})
    for m in range(1, 8):
        b_iz[DELAY[m]] = -100.0
        b_ir[DELAY[m]] = 100.0
        W_hn[DELAY[m], DELAY[m - 1]] = 1.0

    # --- E. Sample-and-Hold Registers ---
    def add_sh_unit(reg_idx, gate_idx, tap_idx):
        # z = sig(100 - 200*gate): 0 when gate=1 (load), 1 when gate=0 (hold)
        b_hz[reg_idx] = 100.0
        W_hz[reg_idx, gate_idx] = -200.0
        # r=1 always, n = tanh(tap)
        b_ir[reg_idx] = 100.0
        W_hn[reg_idx, tap_idx] = 1.0

    add_sh_unit(IDX_R1, IDX_E1, DELAY[0])  # loads d0(1) at t=2 when e_1(1)=1
    add_sh_unit(IDX_R2, IDX_Q2, DELAY[1])  # loads d1(t-1) when q_{t-1}=1
    add_sh_unit(IDX_R3, IDX_P1, DELAY[6])  # loads d6(t-1) when p_{t-1}=1

    # --- F. Gated Readout ---
    # z=0 always, r = sig(gain * (sum_{S0,S1,S3} h_{t-1} - 0.5)), n = tanh(r * d7(t-1))
    b_iz[IDX_GR] = -100.0
    for u in (S0_in + S1_in + S3_in):
        W_hr[IDX_GR, src_to_gru_auto[u]] = gain * 1.0
    b_hr[IDX_GR] = -gain * 0.5
    W_hn[IDX_GR, DELAY[7]] = 1.0

    # --- G. Output Matrix V ---
    inv_a = 1.0 / alpha
    # y[0]: -1 + state_val - p_t
    for u in S0_in: V_out[0, src_to_gru_auto[u]] = 2.0
    for u in S1_in: V_out[0, src_to_gru_auto[u]] = 1.0
    for u in S2_in: V_out[0, src_to_gru_auto[u]] = 0.0
    for u in S3_in: V_out[0, src_to_gru_auto[u]] = -2.0
    V_out[0, IDX_P1] = -1.0

    # y[1]: 0.5 + p_t - 1.5*d7 + 2*R2 - 2*R3
    V_out[1, IDX_P1] = 1.0
    V_out[1, DELAY[7]] = -1.5 * inv_a
    V_out[1, IDX_R2] = 2.0 * inv_a
    V_out[1, IDX_R3] = -2.0 * inv_a

    # y[2]: 1 + 2*R1 - R3
    V_out[2, IDX_R1] = 2.0 * inv_a
    V_out[2, IDX_R3] = -1.0 * inv_a

    # y[3]: 0.5 + q_t + 1.5*G_read + R2 + 2*R3
    V_out[3, IDX_Q2] = 1.0
    V_out[3, IDX_GR] = 1.5 * inv_a
    V_out[3, IDX_R2] = 1.0 * inv_a
    V_out[3, IDX_R3] = 2.0 * inv_a

    # Pack into PyTorch GRU layout (rows: r, z, n)
    W_ih = np.vstack([W_ir, W_iz, W_in])
    W_hh = np.vstack([W_hr, W_hz, W_hn])
    b_ih = np.concatenate([b_ir, b_iz, b_in])
    b_hh = np.concatenate([b_hr, b_hz, b_hn])

    return dict(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V_out, c=c_out)

ans = build_gru_from_source(W, M1=139, M2=69)
np.savez('/work/answer.npz', **ans)

diag = build_gru_from_source(W, M1=5, M2=7)
np.savez('/work/diag_mod.npz', **diag)

for name, d_arr in [('answer.npz', ans), ('diag_mod.npz', diag)]:
    max_mag = max(np.max(np.abs(v)) for v in d_arr.values())
    all_fin = all(np.all(np.isfinite(v)) for v in d_arr.values())
    print(f"\nSaved /work/{name}: all_finite={all_fin}, max_abs_entry={max_mag:.2f} (limit=1048576)")
    for k, v in d_arr.items():
        print(f"  {k}: shape={v.shape}, dtype={v.dtype}, min={v.min():.4g}, max={v.max():.4g}")
