# WHY: Verify exact {0.0, 1.0} gate saturation in /work/answer.npz and /work/diag_c2.npz, and verify 23 Counter 2 wrap cycles and Reg B capture/overwrite/hold cycles from Pass 2 EXECUTE output.
import numpy as np

X = np.load('/work/test_inputs.npy')
d = np.load('/work/pass_2.npz')

# 1. Check bit-exact gate saturation across all active units 0..43 in both networks
for prefix in ['answer', 'diag_c2']:
    z = d[f'{prefix}__update_gate'][:, :, :44]
    r = d[f'{prefix}__reset_gate'][:, :, :44]
    print(f"{prefix}: unique update_gate (0..43) = {np.unique(z)}, unique reset_gate (0..43) = {np.unique(r)}")

# 2. Verify Counter 2 mod-176 sequence & pulse timing in diag_c2
hd = d['diag_c2__state']
yd = d['diag_c2__outputs']
ya = d['answer__outputs']

# Check Counter 2 bits (25..32) and pulse (33) across all 8 sequences and T=4096 steps
c2_bits = (hd[:, :, 25:33] > 0).astype(np.int64)
c2_val = sum(c2_bits[:, :, k] * (1 << k) for k in range(8)) - 80
t_idx = np.arange(4096)  # 0-based index, step t = t_idx + 1
# At t=1 (idx 0): inc2=0 -> c2_val=0, pulse=0
# At t>=2 (idx>=1): inc2=1 every step -> total increments = idx -> c2_val = idx % 176, pulse = 1 iff idx > 0 and idx % 176 == 0
exp_c2_val = t_idx % 176
exp_c2_pulse = ((t_idx > 0) & (t_idx % 176 == 0)).astype(np.float64)

print("\nCounter 2 in diag_c2 across 8 x 4096 steps (23 full mod-176 wraps):")
print("  max |c2_val - exp_c2_val|:", np.max(np.abs(c2_val - exp_c2_val[None, :])))
print("  max |c2_pulse - exp_c2_pulse|:", np.max(np.abs(hd[:, :, 33] - exp_c2_pulse[None, :])))
print("  pulse count per seq:", np.sum(hd[:, :, 33], axis=1).astype(int))
print("  unique values in C2 bits:", np.unique(hd[:, :, 25:33]))

# 3. Verify Reg B (unit 41) capture, overwrite, and zero-drift hold across all 23 cycles
# When pulse fires at idx = 176*m (m=1..23), Reg B loads x[idx, 2] at idx + 1 = 176*m + 1,
# and holds that exact value for idx in [176*m + 1, 176*(m+1)]!
exp_regb = np.zeros((8, 4096), dtype=np.float64)
max_hold_drift = 0.0
for m in range(1, 24):
    load_idx = 176 * m + 1
    end_idx = min(176 * (m + 1) + 1, 4096)
    exp_regb[:, load_idx:end_idx] = X[:, 176 * m : 176 * m + 1, 2]
    # Check exact 0.0 hold drift within each 176-step interval
    drift = np.max(np.abs(hd[:, load_idx:end_idx, 41] - hd[:, load_idx:load_idx+1, 41]))
    max_hold_drift = max(max_hold_drift, drift)

regb_val = hd[:, :, 41] * (2.0**18)
print("\nReg B in diag_c2 across 23 capture/overwrite/hold cycles:")
print("  max |regb_val - expected_x2|:", np.max(np.abs(regb_val - exp_regb)))
print("  max hold drift inside any hold interval:", max_hold_drift)

# 4. Verify output delta (diag_c2 - answer) matches exact V weights for C2_pulse and Reg B
# Note: in answer, C2_pulse == 0 and Reg B == 0 on all 8 sequences of length 4096!
# And all other modules (DFA, C1, delay, Reg A, Reg C, Gated Readout) are identical!
dy = yd - ya
exp_dy0 = 0.5 * exp_c2_pulse[None, :] + 2.0 * exp_regb
exp_dy1 = -1.0 * exp_c2_pulse[None, :] + 0.5 * exp_regb
print("\nOutput delta (diag_c2 - answer) vs theoretical C2_pulse + Reg B contribution:")
print("  y[0] max err:", np.max(np.abs(dy[:, :, 0] - exp_dy0)))
print("  y[1] max err:", np.max(np.abs(dy[:, :, 1] - exp_dy1)))
print("  y[2] max err:", np.max(np.abs(dy[:, :, 2])))
print("  y[3] max err:", np.max(np.abs(dy[:, :, 3])))
