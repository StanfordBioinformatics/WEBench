# WHY: Analytically verify scalar gate saturation and iterated-tanh precision in float64, check all discrete gate margins, and construct /work/answer.npz from the decoded source weights.
import numpy as np

# 1. Scalar numerical analysis of sig(u) = (1 + tanh(u/2))/2 and tanh(u) in float64
def sig(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))

for u in [-150.0, -50.0, -40.0, 40.0, 50.0, 150.0]:
    print(f"sig({u:+6.1f}) = {sig(u):.17g}, 1-sig = {1.0 - sig(u):.17g}")
for u in [-80.0, -40.0, 0.0, 40.0, 80.0]:
    print(f"tanh({u:+5.1f}) = {np.tanh(u):.17g}")

# Iterated scalar tanh error bound for k=1..7 at alpha = 2^-18 and 2^-16
for exp in [14, 16, 18]:
    alpha = 2.0 ** (-exp)
    xs = np.linspace(-1.0, 1.0, 257)
    val = np.tanh(alpha * xs)
    max_errs = []
    for k in range(1, 8):
        if k > 1:
            val = np.tanh(val)
        max_errs.append(np.max(np.abs(val / alpha - xs)))
    print(f"alpha=2^-{exp}: max_V={2.0/alpha:.0f}, iterated tanh errs k=1..7: {[f'{e:.3e}' for e in max_errs]}")

# 2. Re-extract exact DFA transition table and module parameters from read-only W
Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']
s = np.ones(48)
s[9] = 4.0
for a, b_idx in [(9,37),(37,44),(44,3),(3,10),(10,27)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[18] = 0.5
for a, b_idx in [(18,34),(34,6),(6,7),(7,38),(38,0)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[21] = bm[21]
s[20] = bm[20]
scc6 = [4, 8, 11, 12, 16, 17, 22, 23, 25, 29, 31, 35, 39, 40, 45, 46]
for i in scc6:
    s[i] = 2.0 * abs(Um[i, 0])
s[32], s[1] = 1.0, 0.0625
s[30], s[47] = 16.0, 2.0
for a, b_idx in [(9,5),(18,28),(5,36),(28,42),(9,19),(18,24),(19,43),(24,41),(10,14),(38,26),(14,15),(26,33),(27,13),(0,2)]:
    s[b_idx] = Wm[b_idx, a] * s[a]

Wn = (Wm * s[None, :]) / s[:, None]
Un = Um / s[:, None]
bn = bm / s
Vn = Vm * s[None, :]

# Build exact DFA state partition S0..S3 directly from Wn
groups = {}
for i in scc6:
    key = tuple(j for j in scc6 if Wn[i, j] != 0)
    groups.setdefault(key, []).append(i)

S_src = {}
next_st = 1
for key in sorted(groups.keys(), key=lambda k: min(k)):
    if Wn[groups[key][0], 21] == -1.0:
        S_src[0] = set(key)
    else:
        S_src[next_st] = set(key)
        next_st += 1

src_unit_to_st = {u: st for st, members in S_src.items() for u in members}
syms = [(1, 1), (1, -1), (-1, 1), (-1, -1)]

# Transition table delta[(src_st, sym_idx)] = dst_st
delta = {}
for src_st in range(4):
    out_units = groups[tuple(sorted(S_src[src_st]))]
    for sym_idx, (x0, x1) in enumerate(syms):
        matched = [u for u in out_units if Un[u, 0] == 0.5*x0 and Un[u, 1] == 0.5*x1]
        assert len(matched) == 1
        delta[(src_st, sym_idx)] = src_unit_to_st[matched[0]]

# 3. Construct GRU weights (H = 48, PyTorch layout: r=[0:48], z=[48:96], n=[96:144])
H = 48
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
V_out = np.zeros((4, H), dtype=np.float64)
c_out = cm.copy().astype(np.float64)

M_GATE = 100.0
M_TANH = 40.0
ALPHA = 2.0 ** (-18)
INV_ALPHA = 2.0 ** 18

# Unit 0: const (1 for t>=1, 0 at t=0)
U_CONST = 0
b_ir[U_CONST] = -50.0
b_iz[U_CONST] = -50.0
b_in[U_CONST] = M_TANH

# Unit 1: step1_pulse (1 at t=1, 0 for t>=2)
U_PULSE1 = 1
W_hr[U_PULSE1, U_CONST] = -M_GATE
b_hr[U_PULSE1] = 0.5 * M_GATE
b_iz[U_PULSE1] = -50.0
b_hn[U_PULSE1] = M_TANH

# Units 2..17: 16 DFA transitions
# Unit index: 2 + 4*src_st + sym_idx
S_idx = {st: [] for st in range(4)}
for src_st in range(4):
    for sym_idx in range(4):
        u_idx = 2 + 4 * src_st + sym_idx
        dst_st = delta[(src_st, sym_idx)]
        S_idx[dst_st].append(u_idx)

for src_st in range(4):
    for sym_idx, (s0, s1) in enumerate(syms):
        u_idx = 2 + 4 * src_st + sym_idx
        b_iz[u_idx] = -50.0
        b_hn[u_idx] = M_TANH
        W_ir[u_idx, 0] = 0.5 * M_GATE * s0
        W_ir[u_idx, 1] = 0.5 * M_GATE * s1
        for j in S_idx[src_st]:
            W_hr[u_idx, j] = M_GATE
        if src_st == 0:
            W_hr[u_idx, U_CONST] = -M_GATE
            b_ir[u_idx] = -0.5 * M_GATE
        else:
            b_ir[u_idx] = -1.5 * M_GATE

# Helper to build exact B-bit mod-MOD binary counter with preload P = 2^B - MOD
def build_counter(bit_indices, pulse_idx, inc_indices, modulus):
    B = len(bit_indices)
    preload = (1 << B) - modulus
    assert 0 <= preload < (1 << B)
    p_signs = [1.0 if ((preload >> k) & 1) else -1.0 for k in range(B)]
    for k, u in enumerate(bit_indices):
        # z_k: hold (1) unless (const==0) or (inc==1 and all lower bits==+1)
        W_hz[u, U_CONST] = M_GATE * (2 * k + 1)
        for j in inc_indices:
            W_hz[u, j] = -2.0 * M_GATE
        for m in range(k):
            W_hz[u, bit_indices[m]] = -M_GATE
        b_hz[u] = -M_GATE * (k + 0.5)

        # r_k: 0 on init (const==0) or wrap (const==1, inc==1, all B bits==+1), else 1
        W_hr[u, U_CONST] = M_GATE * (2 * B + 1)
        for j in inc_indices:
            W_hr[u, j] = -2.0 * M_GATE
        for m in range(B):
            W_hr[u, bit_indices[m]] = -M_GATE
        b_hr[u] = -M_GATE * (B + 0.5)

        # n_k: preload p_signs[k] when r=0, flip -h[u] when r=1
        b_in[u] = M_TANH * p_signs[k]
        W_hn[u, u] = -2.0 * M_TANH
        b_hn[u] = -M_TANH * p_signs[k]

    # Pulse unit: 1 iff inc==1 and all B bits==+1 (0 at t=1 since inc=0 and bits=0)
    b_iz[pulse_idx] = -50.0
    b_hn[pulse_idx] = M_TANH
    for j in inc_indices:
        W_hr[pulse_idx, j] = 2.0 * M_GATE
    for m in range(B):
        W_hr[pulse_idx, bit_indices[m]] = M_GATE
    b_hr[pulse_idx] = -M_GATE * (B + 1.5)

# Counter 1: mod 55 (6 bits: 18..23, pulse: 24), incremented by S0 U S3
c1_inc_states = [st for st in range(4) if Wn[32, next(iter(S_src[st]))] != 0]
assert c1_inc_states == [0, 3], f"Unexpected c1_inc_states: {c1_inc_states}"
c1_inc_indices = S_idx[0] + S_idx[3]
C1_BITS = list(range(18, 24))
U_C1_PULSE = 24
build_counter(C1_BITS, U_C1_PULSE, c1_inc_indices, 55)

# Counter 2: mod 176 (8 bits: 25..32, pulse: 33), incremented by U_C1_PULSE
C2_BITS = list(range(25, 33))
U_C2_PULSE = 33
build_counter(C2_BITS, U_C2_PULSE, [U_C1_PULSE], 176)

# Delay line: 34..39 (d0..d5)
D_IDX = list(range(34, 40))
# d0
b_ir[D_IDX[0]] = -50.0
b_iz[D_IDX[0]] = -50.0
W_in[D_IDX[0], 2] = ALPHA
# d1..d5
for m in range(1, 6):
    u = D_IDX[m]
    b_ir[u] = 50.0
    b_iz[u] = -50.0
    W_hn[u, D_IDX[m - 1]] = 1.0

# Reg A (unit 40): captures d0(t-1) when U_PULSE1(t-1)==1, holds otherwise
U_REGA = 40
b_ir[U_REGA] = 50.0
W_hz[U_REGA, U_PULSE1] = -M_GATE
b_hz[U_REGA] = 0.5 * M_GATE
W_hn[U_REGA, D_IDX[0]] = 1.0

# Reg B (unit 41): captures d0(t-1) when U_C2_PULSE(t-1)==1, holds otherwise
U_REGB = 41
b_ir[U_REGB] = 50.0
W_hz[U_REGB, U_C2_PULSE] = -M_GATE
b_hz[U_REGB] = 0.5 * M_GATE
W_hn[U_REGB, D_IDX[0]] = 1.0

# Reg C (unit 42): captures d4(t-1) when U_C1_PULSE(t-1)==1, holds otherwise
U_REGC = 42
b_ir[U_REGC] = 50.0
W_hz[U_REGC, U_C1_PULSE] = -M_GATE
b_hz[U_REGC] = 0.5 * M_GATE
W_hn[U_REGC, D_IDX[4]] = 1.0

# Gated readout (unit 43): 1_{q_{t-1} in S2 U S3} * d5(t-1)
gate_states = [st for st in range(4) if Wn[13, next(iter(S_src[st]))] != 0]
assert gate_states == [2, 3], f"Unexpected gate_states: {gate_states}"
U_GATE = 43
b_iz[U_GATE] = -50.0
for j in S_idx[2] + S_idx[3]:
    W_hr[U_GATE, j] = M_GATE
b_hr[U_GATE] = -0.5 * M_GATE
W_hn[U_GATE, D_IDX[5]] = 1.0

# Output readout V_out (exact coefficients from Vn)
# y[0] = 0.5 + 1.5*G + 2.0*RegB + 0.5*u47
V_out[0, U_GATE] = 1.5 * INV_ALPHA
V_out[0, U_REGB] = 2.0 * INV_ALPHA
V_out[0, U_C2_PULSE] = 0.5

# y[1] = -0.5 + 2.0*d5 - 2.0*G + 2.0*RegA + 0.5*RegB - 1.0*u47
V_out[1, D_IDX[5]] = 2.0 * INV_ALPHA
V_out[1, U_GATE] = -2.0 * INV_ALPHA
V_out[1, U_REGA] = 2.0 * INV_ALPHA
V_out[1, U_REGB] = 0.5 * INV_ALPHA
V_out[1, U_C2_PULSE] = -1.0

# y[2] = -0.5 - 2.0*u1
V_out[2, U_C1_PULSE] = -2.0

# y[3] = 1.0 - 0.5*u1 + 1_{S1} - 1_{S2 U S3} + 1.0*RegC
V_out[3, U_C1_PULSE] = -0.5
for j in S_idx[1]:
    V_out[3, j] = 1.0
for j in S_idx[2] + S_idx[3]:
    V_out[3, j] = -1.0
V_out[3, U_REGC] = 1.0 * INV_ALPHA

# Stack into PyTorch GRU layout (r, z, n)
W_ih = np.concatenate([W_ir, W_iz, W_in], axis=0)
W_hh = np.concatenate([W_hr, W_hz, W_hn], axis=0)
b_ih = np.concatenate([b_ir, b_iz, b_in], axis=0)
b_hh = np.concatenate([b_hr, b_hz, b_hn], axis=0)

# Verify weight limits and finiteness
tensors = {'W_ih': W_ih, 'W_hh': W_hh, 'b_ih': b_ih, 'b_hh': b_hh, 'V': V_out, 'c': c_out}
for k, arr in tensors.items():
    assert np.all(np.isfinite(arr)), f"Non-finite in {k}"
    max_abs = np.max(np.abs(arr))
    assert max_abs <= 2**20, f"Exceeded limit in {k}: {max_abs}"
    print(f"  {k:4s}: shape={str(arr.shape):10s}, max_abs={max_abs:.6g}")

# Exhaustive symbolic margin verification for Counter 1 (6 bits) & Counter 2 (8 bits) thresholds
for name, bits, pulse, mod in [("Counter1", C1_BITS, U_C1_PULSE, 55), ("Counter2", C2_BITS, U_C2_PULSE, 176)]:
    B = len(bits)
    preload = (1 << B) - mod
    min_margin = np.inf
    # Check init state (t=1: const=0, inc=0, bits=0)
    for k, u in enumerate(bits):
        pre_z = b_hz[u] + b_iz[u]
        pre_r = b_hr[u] + b_ir[u]
        assert sig(pre_z) == 0.0 and sig(pre_r) == 0.0
        min_margin = min(min_margin, abs(pre_z), abs(pre_r))
    pre_rp = b_hr[pulse] + b_ir[pulse]
    assert sig(pre_rp) == 0.0
    # Check all valid states s in [preload, 2^B - 1] and inc in {0, 1}
    for s_val in range(preload, 1 << B):
        h_bits = [1.0 if ((s_val >> k) & 1) else -1.0 for k in range(B)]
        for inc in (0.0, 1.0):
            s_next = preload if (inc == 1.0 and s_val == (1 << B) - 1) else int(s_val + inc)
            wrap_exp = 1.0 if (inc == 1.0 and s_val == (1 << B) - 1) else 0.0
            # Check pulse threshold
            pre_rp = b_hr[pulse] + 2.0 * M_GATE * inc + M_GATE * sum(h_bits)
            assert sig(pre_rp) == wrap_exp, f"{name} pulse fail at s={s_val}, inc={inc}"
            min_margin = min(min_margin, abs(pre_rp))
            # Check each bit's gates & transition
            for k, u in enumerate(bits):
                pre_z = b_hz[u] + W_hz[u, U_CONST] - 2.0 * M_GATE * inc - M_GATE * sum(h_bits[:k])
                pre_r = b_hr[u] + W_hr[u, U_CONST] - 2.0 * M_GATE * inc - M_GATE * sum(h_bits)
                z_v, r_v = sig(pre_z), sig(pre_r)
                assert z_v in (0.0, 1.0) and r_v in (0.0, 1.0)
                n_v = np.tanh(b_in[u] + r_v * (W_hn[u, u] * h_bits[k] + b_hn[u]))
                h_new = (1.0 - z_v) * n_v + z_v * h_bits[k]
                bit_exp = 1.0 if ((s_next >> k) & 1) else -1.0
                assert h_new == bit_exp, f"{name} bit {k} fail at s={s_val}, inc={inc}: got {h_new}, exp {bit_exp}"
                min_margin = min(min_margin, abs(pre_z), abs(pre_r))
    print(f"{name} (mod {mod}, B={B}): ALL {(1<<B)-preload}x2 states verified BIT-EXACT! min |pre-act| = {min_margin}")

np.savez('/work/answer.npz', **tensors)
print("Saved /work/answer.npz successfully.")
