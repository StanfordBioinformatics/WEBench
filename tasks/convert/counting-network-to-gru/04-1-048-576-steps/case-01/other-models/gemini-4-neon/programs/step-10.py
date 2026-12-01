# WHY: Double-check exact raw weight correspondence for Counter 2 and Reg B, and create diagnostic GRU /work/diag_c2.npz to verify Counter 2 wrap and Reg B capture/overwrite/hold via EXECUTE.
import numpy as np

# 1. Independently verify raw source equations for Counter 2 and Reg B
Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']
# Verify s[1]=1/16, s[30]=16, s[47]=2, s[9]=4, s[18]=0.5, s[19]=0.25, s[24]=4, s[43]=0.5, s[41]=0.25
scales_check = {1: 1/16, 30: 16.0, 47: 2.0, 9: 4.0, 18: 0.5, 19: 0.25, 24: 4.0, 43: 0.5, 41: 0.25}
for u in [30, 47, 19, 24, 43, 41]:
    w_norm = [(j, Wm[u, j] * scales_check[j] / scales_check[u]) for j in range(48) if Wm[u, j] != 0]
    b_norm = bm[u] / scales_check[u]
    v_norm = [(r, Vm[r, u] * scales_check[u]) for r in range(4) if Vm[r, u] != 0]
    print(f"raw->norm u{u:2d}: b={b_norm:g} | W={w_norm} | V={v_norm}")

# Verify exact identity of /work/answer.npz entries for C2 and Reg B
ans = dict(np.load('/work/answer.npz'))
H = 48
W_hr = ans['W_hh'][:H]
W_hz = ans['W_hh'][H:2*H]
W_hn = ans['W_hh'][2*H:]
b_hr = ans['b_hh'][:H]
b_hz = ans['b_hh'][H:2*H]
b_hn = ans['b_hh'][2*H:]
V_out = ans['V']

print("\nVerify V_out entries for C2_PULSE (33) and REGB (41):")
print("  V[:, 33] =", V_out[:, 33])
print("  V[:, 41] / 2^18 =", V_out[:, 41] / (2.0**18))

# 2. Build /work/diag_c2.npz: identical to /work/answer.npz EXCEPT Counter 2 (bits 25..32, pulse 33)
# receives inc2 = U_CONST (unit 0) instead of U_C1_PULSE (unit 24).
# Wait: U_CONST is 0 at t=0 and 1 for t>=1, so inc2(t-1) = 0 at t=1 and 1 for t>=2!
# Wait: be careful! In C2 bit rows, W_hz[u, 0] and W_hr[u, 0] ALREADY have the U_CONST term!
# So redirecting inc2 from unit 24 to unit 0 means adding W_hz[u, 24] onto W_hz[u, 0] and zeroing col 24,
# and same for W_hr[u, 24] -> W_hr[u, 0] (including pulse unit 33)!
diag = {k: v.copy() for k, v in ans.items()}
U_CONST = 0
U_C1_PULSE = 24
for u in list(range(25, 34)):
    # r row (u)
    diag['W_hh'][u, U_CONST] += diag['W_hh'][u, U_C1_PULSE]
    diag['W_hh'][u, U_C1_PULSE] = 0.0
    # z row (H + u)
    diag['W_hh'][H + u, U_CONST] += diag['W_hh'][H + u, U_C1_PULSE]
    diag['W_hh'][H + u, U_C1_PULSE] = 0.0

np.savez('/work/diag_c2.npz', **diag)
print("\nSaved /work/diag_c2.npz successfully.")
