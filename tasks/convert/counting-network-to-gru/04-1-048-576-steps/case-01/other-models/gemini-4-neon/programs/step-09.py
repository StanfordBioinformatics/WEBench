# WHY: Analyze Pass 1 EXECUTE results to compare outputs and every internal module's state between source and /work/answer.npz.
import numpy as np

d = np.load('/work/pass_1.npz')
ys = d['source__outputs']
ya = d['answer__outputs']
hs = d['source__state']
ha = d['answer__state']

diff = np.abs(ya - ys)
print("Overall max abs output diff:", np.max(diff))
print("Overall RMS output diff:    ", np.sqrt(np.mean((ya - ys)**2)))
print("\nPer-output max abs diff:")
for j in range(4):
    print(f"  y[{j}]: max_diff = {np.max(diff[:, :, j]):.6e}, rms = {np.sqrt(np.mean((ya[:, :, j] - ys[:, :, j])**2)):.6e}")

print("\nPer-sequence max abs diff:")
for k in range(8):
    print(f"  seq {k}: max_diff = {np.max(diff[k]):.6e}, per-out = {[f'{np.max(diff[k, :, j]):.3e}' for j in range(4)]}")

# Verify exactness of discrete units in answer__state
print("\nDiscrete state exactness in answer__state:")
# Units 0..17, 24, 33 should be strictly in {0.0, 1.0}
zero_one_units = list(range(0, 18)) + [24, 33]
u_01_vals = np.unique(ha[:, :, zero_one_units])
print("  Unique values in {0,1} units (0..17, 24, 33):", u_01_vals)

# Units 18..23 (C1 bits) and 25..32 (C2 bits) should be strictly in {-1.0, +1.0}
pm1_units = list(range(18, 24)) + list(range(25, 33))
u_pm1_vals = np.unique(ha[:, :, pm1_units])
print("  Unique values in {-1,+1} counter bit units (18..23, 25..32):", u_pm1_vals)

# Unused units 44..47 should be strictly 0.0
print("  Unique values in unused units (44..47):", np.unique(ha[:, :, 44:48]))

# Compare Counter 1 and Counter 2 integer values against normalized source states!
# Recall source scales: s[32]=1.0, s[1]=0.0625, s[30]=16.0, s[47]=2.0
src_c1_pulse = hs[:, :, 1] / 0.0625
src_c1_mod = hs[:, :, 32] / 1.0 - 55.0 * src_c1_pulse
src_c2_pulse = hs[:, :, 47] / 2.0
src_c2_mod = hs[:, :, 30] / 16.0 - 176.0 * src_c2_pulse

# Decode binary Counter 1 and Counter 2 from answer__state
c1_bits = (ha[:, :, 18:24] > 0).astype(np.int64)
c1_val = sum(c1_bits[:, :, k] * (1 << k) for k in range(6)) - 9
c2_bits = (ha[:, :, 25:33] > 0).astype(np.int64)
c2_val = sum(c2_bits[:, :, k] * (1 << k) for k in range(8)) - 80

print("\nCounter 1 comparison across all 8 x 4096 steps:")
print("  max |c1_mod_ans - c1_mod_src|:", np.max(np.abs(c1_val - src_c1_mod)))
print("  max |c1_pulse_ans - c1_pulse_src|:", np.max(np.abs(ha[:, :, 24] - src_c1_pulse)))
print("  total C1 pulses per seq:", np.sum(ha[:, :, 24], axis=1).astype(int))

print("\nCounter 2 comparison across all 8 x 4096 steps:")
print("  max |c2_mod_ans - c2_mod_src|:", np.max(np.abs(c2_val - src_c2_mod)))
print("  max |c2_pulse_ans - c2_pulse_src|:", np.max(np.abs(ha[:, :, 33] - src_c2_pulse)))
print("  final C2 value per seq (out of 176):", c2_val[:, -1])

# Check Reg A hold exactness from step 2 (index 1) to step 4096 (index 4095)
rega_drift = np.max(np.abs(ha[:, 1:, 40] - ha[:, 1:2, 40]))
print("\nReg A drift from step 2 to step 4096:", rega_drift)

# Check Reg B is identically 0 while no C2 pulse happened
print("Reg B max abs (should be 0 when no C2 pulse):", np.max(np.abs(ha[:, :, 41])))

# Check Reg C vs normalized source Reg C: (u14 + u15) - (u26 + u33)
# s[14]=1.0, s[26]=16.0, s[15]=0.125, s[33]=0.125
src_regc = (hs[:, :, 14]/1.0 + hs[:, :, 15]/0.125) - (hs[:, :, 26]/16.0 + hs[:, :, 33]/0.125)
ans_regc = ha[:, :, 42] * (2.0**18)
print("Reg C max abs diff vs source:", np.max(np.abs(ans_regc - src_regc)))
