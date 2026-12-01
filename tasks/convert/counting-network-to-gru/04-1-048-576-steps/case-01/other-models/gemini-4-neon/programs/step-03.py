# WHY: Determine the exact power-of-two scale factor for each of the 48 units and display the unscaled equations of every module.
import numpy as np

Wm, Um, bm, Vm, cm = W['W'], W['U'], W['b'], W['V'], W['c']

# Let's infer scale factors s_i (powers of 2) cleanly from the structure we observed:
# First check U, b, W entries to see exact scales.
# For each unit i, let's inspect log2 of absolute values of nonzero entries in b[i], U[i,:], W[i,:], V[:,i].
s = np.ones(48)

# 1. Delay line + inputs:
# u9 = relu(4 * x2) -> s[9] = 4
s[9] = 4.0
s[37] = s[9] * Wm[37, 9]
s[44] = s[37] * Wm[44, 37]
s[3]  = s[44] * Wm[3, 44]
s[10] = s[3]  * Wm[10, 3]
s[27] = s[10] * Wm[27, 10]

# u18 = relu(-0.5 * x2) -> s[18] = 0.5
s[18] = 0.5
s[34] = s[18] * Wm[34, 18]
s[6]  = s[34] * Wm[6, 34]
s[7]  = s[6]  * Wm[7, 6]
s[38] = s[7]  * Wm[38, 7]
s[0]  = s[38] * Wm[0, 38]

# 2. Const and step-1 pulse:
s[21] = bm[21]  # 4.0
s[20] = bm[20]  # 2.0

# 3. Finite automaton (SCC 6): each unit has U[:,0] and U[:,1] with equal magnitude!
# Let's check: for each unit in SCC 6, |U[i,0]| == |U[i,1]|. What is the natural scale?
# Notice u4 has b=-2, U=(-1, 1), V=(3, 0.5); u11 has b=-1, U=(0.5, 0.5), W[11,11]=1.0!
# Wait: if U[i,0] = +/- 0.5 and U[i,1] = +/- 0.5, and b = -1 (or 0 with -u21), then when x0,x1 match, U*x = +1!
# Wait: if h is 0 or 1, and state transition is relu(h_prev + (x0_match + x1_match)/2 - 1) = relu(h_prev + 0.5*s0*x0 + 0.5*s1*x1 - 1)
# Let's check: when h_prev=1 and x matches, 1 + 0.5 + 0.5 - 1 = 1! When x doesn't match, 1 + 0 - 1 = 0 or 1 - 1 - 1 = -1!
# When h_prev=0 and x matches, 0 + 1 - 1 = 0!
# YES! So for every unit in SCC 6, the natural scale is s_i = 2 * |U[i,0]|!
scc6 = [4, 8, 11, 12, 16, 17, 22, 23, 25, 29, 31, 35, 39, 40, 45, 46]
for i in scc6:
    s[i] = 2.0 * abs(Um[i, 0])

# 4. Counter 1: u1, u32. Look at W[32, 16] = 16, W[1, 16] = 1. Since s[16] = 2*0.03125 = 0.0625:
# W_unscaled[32, 16] = W[32, 16] * s[16] / s[32] = 16 * 0.0625 / s[32] = 1 / s[32].
# So if counter increments by 1 per automaton pulse, s[32] = 1.0!
# Wait: W[1, 16] = 1 -> 1 * 0.0625 / s[1] = 1 -> s[1] = 0.0625!
# Let's check b[1] / s[1] = -3.375 / 0.0625 = -54! And W[1,1] = -55!
s[32] = 1.0
s[1] = 0.0625

# 5. Counter 2: u30, u47. Look at W[30, 1] = 256, W[47, 1] = 32.
# With s[1] = 0.0625: W[30, 1] * s[1] = 16 -> s[30] = 16.0; W[47, 1] * s[1] = 2 -> s[47] = 2.0.
s[30] = 16.0
s[47] = 2.0

# 6. Reg A (u5, u28, u36, u42):
# u5 has W[5, 9] = 2.0, s[9]=4 -> s[5] = 8.0. Check b[5]/8 = -1, W[5,20]*s[20]/8 = 4*2/8 = 1!
# u28 has W[28, 18] = 2.0, s[18]=0.5 -> s[28] = 1.0. Check b[28]/1 = -1, W[28,20]*s[20]/1 = 0.5*2/1 = 1!
# u36 has W[36, 5] = 0.0625, s[5]=8 -> s[36] = 0.5.
# u42 has W[42, 28] = 8.0, s[28]=1 -> s[42] = 8.0.
s[5]  = Wm[5, 9] * s[9]
s[28] = Wm[28, 18] * s[18]
s[36] = Wm[36, 5] * s[5]
s[42] = Wm[42, 28] * s[28]

# 7. Reg B (u19, u24, u43, u41):
s[19] = Wm[19, 9] * s[9]
s[24] = Wm[24, 18] * s[18]
s[43] = Wm[43, 19] * s[19]
s[41] = Wm[41, 24] * s[24]

# 8. Reg C (u14, u26, u15, u33):
s[14] = Wm[14, 10] * s[10]
s[26] = Wm[26, 38] * s[38]
s[15] = Wm[15, 14] * s[14]
s[33] = Wm[33, 26] * s[26]

# 9. Gated readout (u13, u2):
s[13] = Wm[13, 27] * s[27]
s[2]  = Wm[2, 0] * s[0]

# Check all s are powers of 2!
log2s = np.log2(s)
assert np.all(log2s == np.round(log2s)), f"Non power-of-2 scales: {log2s}"
print("All inferred scales are exact powers of 2!")

# Apply unscaling: h_new = h_old / s -> W_new[i,j] = W[i,j] * s[j] / s[i], U_new[i] = U[i]/s[i], b_new[i] = b[i]/s[i], V_new[:,j] = V[:,j]*s[j]
Wn = (Wm * s[None, :]) / s[:, None]
Un = Um / s[:, None]
bn = bm / s
Vn = Vm * s[None, :]

def show_group(name, nodes):
    print(f"\n=== {name} ===")
    for i in nodes:
        w_t = [(j, float(Wn[i, j])) for j in range(48) if Wn[i, j] != 0]
        u_t = [(k, float(Un[i, k])) for k in range(3) if Un[i, k] != 0]
        v_t = [(r, float(Vn[r, i])) for r in range(4) if Vn[r, i] != 0]
        print(f"  u{i:2d} (s=2^{int(log2s[i]):+d}): b={bn[i]:g} | U={u_t} | W={w_t} | V={v_t}")

show_group("Const & Step-1 Pulse", [21, 20])
show_group("Finite Automaton (SCC 6)", scc6)
show_group("Counter 1", [32, 1])
show_group("Counter 2", [30, 47])
show_group("Delay line + (pos)", [9, 37, 44, 3, 10, 27])
show_group("Delay line - (neg)", [18, 34, 6, 7, 38, 0])
show_group("Reg A (step-1 pulse -> step 2 hold)", [5, 28, 36, 42])
show_group("Reg B (counter 2 hold)", [19, 24, 43, 41])
show_group("Reg C (counter 1 hold)", [14, 26, 15, 33])
show_group("Gated Readout", [13, 2])

print("\n=== Output equations y = Vn @ h_norm + c ===")
for r in range(4):
    terms = [(j, float(Vn[r, j])) for j in range(48) if Vn[r, j] != 0]
    print(f"  y[{r}] = {cm[r]:g} + {terms}")
