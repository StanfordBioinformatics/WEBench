# WHY: Compute the exact power-of-two rescaling for all 52 units and print the canonical unscaled equations for every subsystem and the 4 linear outputs.
import numpy as np
from fractions import Fraction

Wm = W['W']
Um = W['U']
bm = W['b']
Vm = W['V']
cm = W['c']

auto = sorted([4, 5, 6, 16, 22, 23, 26, 28, 31, 37, 40, 41, 42, 44, 45, 49])
dpos = [11, 7, 48, 30, 47, 19, 50, 18]
dneg = [20, 14, 0, 24, 46, 10, 34, 25]

d = {}
# Clock
d[2] = 0.125   # b=0.125 -> b_tilde = 1
d[36] = 0.0625 # b=0.0625 -> b_tilde = 1

# Automaton: d[i] = 2 * |U[i,0]| so U_tilde in {-0.5, +0.5}
for i in auto:
    d[i] = 2.0 * abs(Um[i, 0])

# Delay lines: propagate scale from U[:,2]
d[11] = abs(Um[11, 2])
for prev, cur in zip(dpos[:-1], dpos[1:]):
    d[cur] = Wm[cur, prev] * d[prev]

d[20] = abs(Um[20, 2])
for prev, cur in zip(dneg[:-1], dneg[1:]):
    d[cur] = Wm[cur, prev] * d[prev]

# Counters: check W_in from auto into u12 and u33, and from u12 into u21 and u27
# u12 has W[12, 4]=1.0, d[4]=2.0 -> W[12,4]*d[4] = 2.0. Let's check all auto inputs to u12 and u33
print("Counter 1 inputs (W[i,j]*d[j]):")
for u in [12, 33]:
    terms = [(j, Wm[u, j]*d[j]) for j in auto if Wm[u, j] != 0]
    print(f"  u{u}: b={bm[u]}, W_self={Wm[u,u]}, from_auto={terms}")
# Pick d[12] and d[33] so auto increment weight is 1 (or let's inspect ratio first)
d[12] = Wm[12, 4] * d[4]     # = 2.0
d[33] = Wm[33, 4] * d[4]     # = 0.0625
print(f"With d[12]={d[12]}, d[33]={d[33]}:")
for u in [12, 33]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"  u{u}: b_t={bm[u]/d[u]}, W_t={row}")

# Counter 2: inputs from u12, u21, u27
d[21] = Wm[21, 12] * d[12]
d[27] = Wm[27, 12] * d[12]
print(f"\nCounter 2 with d[21]={d[21]}, d[27]={d[27]}:")
for u in [21, 27]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"  u{u}: b_t={bm[u]/d[u]}, W_t={row}")

# Sample-and-hold 1: u32, u1 (pos), u13, u35 (neg)
d[32] = Wm[32, 11] * d[11]
d[1]  = Wm[1, 32]  * d[32]
d[13] = Wm[13, 20] * d[20]
d[35] = Wm[35, 13] * d[13]

# Sample-and-hold 2: u8, u29 (pos), u9, u17 (neg)
d[8]  = Wm[8, 7]  * d[7]
d[29] = Wm[29, 8] * d[8]
d[9]  = Wm[9, 14] * d[14]
d[17] = Wm[17, 9] * d[9]

# Sample-and-hold 3: u15, u38 (pos), u43, u51 (neg)
d[15] = Wm[15, 50] * d[50]
d[38] = Wm[38, 15] * d[15]
d[43] = Wm[43, 34] * d[34]
d[51] = Wm[51, 43] * d[43]

# Readout: u39 (pos from u18), u3 (neg from u25)
d[39] = Wm[39, 18] * d[18]
d[3]  = Wm[3, 25]  * d[25]

# Verify all scales are powers of 2!
for i in range(52):
    val = d[i]
    exp = np.log2(val)
    assert abs(exp - round(exp)) < 1e-12, f"u{i} scale {val} not power of 2!"
print("\nAll 52 scales are exact powers of 2!")

# Print canonical equations for every non-auto, non-delay unit:
print("\n--- CLOCK ---")
for u in [2, 36]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"u{u:02d} (d={d[u]:g}): b={bm[u]/d[u]:g}, W={row}")

print("\n--- SAMPLE AND HOLD 1 (u32, u1 | u13, u35) ---")
for u in [32, 1, 13, 35]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"u{u:02d} (d={d[u]:g}): b={bm[u]/d[u]:g}, W={row}")

print("\n--- SAMPLE AND HOLD 2 (u8, u29 | u9, u17) ---")
for u in [8, 29, 9, 17]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"u{u:02d} (d={d[u]:g}): b={bm[u]/d[u]:g}, W={row}")

print("\n--- SAMPLE AND HOLD 3 (u15, u38 | u43, u51) ---")
for u in [15, 38, 43, 51]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"u{u:02d} (d={d[u]:g}): b={bm[u]/d[u]:g}, W={row}")

print("\n--- GATED READOUT (u39 | u3) ---")
for u in [39, 3]:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    print(f"u{u:02d} (d={d[u]:g}): b={bm[u]/d[u]:g}, W={row}")

print("\n--- AUTOMATON ---")
for u in auto:
    row = [(j, Wm[u, j]*d[j]/d[u]) for j in range(52) if Wm[u, j] != 0]
    u_t = (Um[u, 0]/d[u], Um[u, 1]/d[u])
    print(f"u{u:02d} (d={d[u]:g}): U={u_t}, b={bm[u]/d[u]:g}, W={row}")

print("\n--- OUTPUTS y = V_tilde @ h_tilde + c ---")
for k in range(4):
    terms = [(j, Vm[k, j]*d[j]) for j in range(52) if Vm[k, j] != 0]
    print(f"y[{k}] = {cm[k]:g} + " + " + ".join(f"({w:g})*u{j:02d}" for j, w in terms))
