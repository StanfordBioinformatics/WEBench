# WHY: Analyze /work/pass_1.npz outputs and hidden states to compare /work/answer.npz against source across all 8 sequences and 4096 steps.
import numpy as np

p1 = np.load('/work/pass_1.npz')
ys = p1['source__outputs']   # [8, 4096, 4]
ya = p1['answer__outputs']   # [8, 4096, 4]
hs = p1['source__state']     # [8, 4096, 52]
ha = p1['answer__state']     # [8, 4096, 51]

diff = np.abs(ya - ys)
print(f"OVERALL max |yhat - y| across all 8 seqs x 4096 steps x 4 outputs: {diff.max():.6e}")
print("Max abs diff per output j=0..3:", [f"{diff[:, :, j].max():.6e}" for j in range(4)])
print("Max abs diff per sequence s=0..7:")
for s in range(8):
    print(f"  seq {s}: max={diff[s].max():.6e}, per_out={[f'{diff[s, :, j].max():.3e}' for j in range(4)]}")

# Compute canonical source states h_tilde = h_source / d
Wm, Um = W['W'], W['U']
auto = sorted([4, 5, 6, 16, 22, 23, 26, 28, 31, 37, 40, 41, 42, 44, 45, 49])
dpos = [11, 7, 48, 30, 47, 19, 50, 18]
dneg = [20, 14, 0, 24, 46, 10, 34, 25]
d = {2: 0.125, 36: 0.0625}
for i in auto: d[i] = 2.0 * abs(Um[i, 0])
d[11] = abs(Um[11, 2])
for a, b_ in zip(dpos[:-1], dpos[1:]): d[b_] = Wm[b_, a] * d[a]
d[20] = abs(Um[20, 2])
for a, b_ in zip(dneg[:-1], dneg[1:]): d[b_] = Wm[b_, a] * d[a]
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
hst = hs / D[None, None, :]

# Check digital subsystems for EXACT 0.0 error!
print("\nInternal subsystem checks (across all 8 x 4096 steps):")
print("  Clock c1 max err:", np.max(np.abs(ha[:, :, 0] - hst[:, :, 2])))
print("  Clock e1 max err:", np.max(np.abs(ha[:, :, 1] - hst[:, :, 36])))

auto_err = np.max(np.abs(ha[:, :, 2:18] - hst[:, :, auto]))
auto_counts = ha[:, :, 2:18].sum(axis=(0, 1))
print(f"  Automaton 16 units max err: {auto_err}, min visits across 16 transitions: {auto_counts.min():.0f}")

# Check Counter 1 binary value vs (u33 - 139*u12) and pulse p1 vs u12
cnt1_bits = ha[:, :, 18:26]
print("  Counter 1 bits unique values:", np.unique(cnt1_bits))
c1_gru = np.sum(((cnt1_bits + 1.0) / 2.0) * (2.0 ** np.arange(8))[None, None, :], axis=-1) - 117.0
c1_src = hst[:, :, 33] - 139.0 * hst[:, :, 12]
p1_err = np.max(np.abs(ha[:, :, 26] - hst[:, :, 12]))
print(f"  Counter 1 mod-139 value max err: {np.max(np.abs(c1_gru - c1_src))}, pulse p1 max err: {p1_err}, total p1 fires: {ha[:, :, 26].sum():.0f}")

# Check Seq 5 specifically around pause-at-138 (t=138..155, 0-indexed 137..154)
print("  Seq 5 around pause-at-138 (t=138..153):")
for t in range(137, 153):
    print(f"    t={t+1}: c1_src={c1_src[5,t]:3.0f} c1_gru={c1_gru[5,t]:3.0f} | p1_src={hst[5,t,12]:.0f} p1_gru={ha[5,t,26]:.0f}")

# Check Counter 2 binary value vs (u27 - 69*u21) and pulse q2 vs u21
cnt2_bits = ha[:, :, 27:34]
print("  Counter 2 bits unique values:", np.unique(cnt2_bits))
c2_gru = np.sum(((cnt2_bits + 1.0) / 2.0) * (2.0 ** np.arange(7))[None, None, :], axis=-1) - 59.0
c2_src = hst[:, :, 27] - 69.0 * hst[:, :, 21]
q2_err = np.max(np.abs(ha[:, :, 34] - hst[:, :, 21]))
print(f"  Counter 2 mod-69 value max err: {np.max(np.abs(c2_gru - c2_src))}, max c2 reached: {c2_gru.max():.0f}, pulse q2 max err: {q2_err}")

# Check analogue subsystems
inv_a = 2.0 ** 17
d_src = hst[:, :, dpos] - hst[:, :, dneg]
d_gru = ha[:, :, 35:43] * inv_a
print(f"  Delay line (8 taps) max err: {np.max(np.abs(d_gru - d_src)):.6e}")

r1_src = (hst[:, :, 32] + hst[:, :, 1]) - (hst[:, :, 13] + hst[:, :, 35])
r1_gru = ha[:, :, 43] * inv_a
print(f"  S&H 1 max err: {np.max(np.abs(r1_gru - r1_src)):.6e}, drift (step 2 vs step 4096): {np.max(np.abs(ha[:, 4095, 43] - ha[:, 1, 43]))}")

r3_src = (hst[:, :, 15] + hst[:, :, 38]) - (hst[:, :, 43] + hst[:, :, 51])
r3_gru = ha[:, :, 45] * inv_a
print(f"  S&H 3 max err: {np.max(np.abs(r3_gru - r3_src)):.6e}")

gr_src = hst[:, :, 39] - hst[:, :, 3]
gr_gru = ha[:, :, 46] * inv_a
print(f"  Gated readout max err: {np.max(np.abs(gr_gru - gr_src)):.6e}")

print(f"  Unused units 47..50 max abs: {np.max(np.abs(ha[:, :, 47:51]))}")
