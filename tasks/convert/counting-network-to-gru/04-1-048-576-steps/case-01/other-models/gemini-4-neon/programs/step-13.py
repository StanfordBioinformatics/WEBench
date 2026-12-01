# WHY: Audit Pass 1 DFA transition-by-transition agreement with source, confirm 100% accounting of all source weight entries, and inspect /work/answer.npz integrity.
import numpy as np

# 1. Verify every single nonzero entry in W, U, b, V, c was accounted for by our symbolic model
Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']
s = np.ones(48)
s[9] = 4.0
for a, b_idx in [(9,37),(37,44),(44,3),(3,10),(10,27)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[18] = 0.5
for a, b_idx in [(18,34),(34,6),(6,7),(7,38),(38,0)]:
    s[b_idx] = s[a] * Wm[b_idx, a]
s[21], s[20] = bm[21], bm[20]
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

# Verify exact 1-to-1 mapping of all 16 DFA transitions in Pass 1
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
syms = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
# Map GRU unit (2 + 4*src_st + sym_idx) -> corresponding source unit index
gru_to_src_dfa = {}
for src_st in range(4):
    out_units = groups[tuple(sorted(S_src[src_st]))]
    for sym_idx, (x0, x1) in enumerate(syms):
        matched = [u for u in out_units if Un[u, 0] == 0.5*x0 and Un[u, 1] == 0.5*x1]
        gru_to_src_dfa[2 + 4*src_st + sym_idx] = matched[0]

p1 = np.load('/work/pass_1.npz')
hs = p1['source__state']
ha = p1['answer__state']

max_dfa_diff = 0.0
visit_counts = {}
for gru_u, src_u in gru_to_src_dfa.items():
    src_norm = hs[:, :, src_u] / s[src_u]
    ans_val = ha[:, :, gru_u]
    max_dfa_diff = max(max_dfa_diff, np.max(np.abs(ans_val - src_norm)))
    visit_counts[gru_u] = int(np.sum(ans_val))

print("All 16 DFA transition units max |ans - src_norm| across 8 x 4096 steps:", max_dfa_diff)
print("Min / Max visit counts across all 16 transitions in Pass 1:", min(visit_counts.values()), "/", max(visit_counts.values()))
assert min(visit_counts.values()) > 0, "Some DFA transition was not visited!"

# Also verify delay line taps d0..d5 and Gated Readout vs source in Pass 1
delay_pairs = [(9, 18), (37, 34), (44, 6), (3, 7), (10, 38), (27, 0)]
for m, (up, un) in enumerate(delay_pairs):
    src_dm = hs[:, :, up] / s[up] - hs[:, :, un] / s[un]
    ans_dm = ha[:, :, 34 + m] * (2.0**18)
    print(f"Delay tap d{m} max abs diff vs source: {np.max(np.abs(ans_dm - src_dm)):.6e}")

src_gate = hs[:, :, 13] / s[13] - hs[:, :, 2] / s[2]
ans_gate = ha[:, :, 43] * (2.0**18)
print(f"Gated readout max abs diff vs source: {np.max(np.abs(ans_gate - src_gate)):.6e}")

src_rega = (hs[:, :, 5]/s[5] + hs[:, :, 36]/s[36]) - (hs[:, :, 28]/s[28] + hs[:, :, 42]/s[42])
ans_rega = ha[:, :, 40] * (2.0**18)
print(f"Reg A max abs diff vs source:         {np.max(np.abs(ans_rega - src_rega)):.6e}")

# Verify /work/answer.npz schema, dtypes, shapes, finiteness, bounds
ans = np.load('/work/answer.npz')
expected_keys = {'W_ih': (144, 3), 'W_hh': (144, 48), 'b_ih': (144,), 'b_hh': (144,), 'V': (4, 48), 'c': (4,)}
assert set(ans.files) == set(expected_keys.keys()), f"Keys mismatch: {ans.files}"
for k, shp in expected_keys.items():
    arr = ans[k]
    assert arr.shape == shp and arr.dtype == np.float64 and np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 2**20
print("\n/work/answer.npz verified: exact keys, shapes, float64 dtype, all finite, all |w| <= 2^20.")
