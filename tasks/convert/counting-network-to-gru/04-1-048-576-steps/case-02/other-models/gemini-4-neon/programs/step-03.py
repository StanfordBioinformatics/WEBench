# WHY: Recover exact power-of-two scale factors for all 52 hidden units and display the unscaled equations of every subsystem (clock, automaton, counters, delay lines, sample-and-hold registers, gated readout, and outputs).
import numpy as np
from fractions import Fraction

Wm = W['W']
Um = W['U']
bm = W['b']
Vm = W['V']
cm = W['c']

def to_frac(x):
    return str(Fraction(float(x)).limit_denominator(1024))

# Let's determine natural power-of-two scales d[i] such that h_i = d[i] * h_tilde_i.
# Start by inspecting the automaton (16 units), clock (2), counters (4), delay lines (16), S&H (12), readout (2).
clock = [2, 36]
auto = sorted([4, 5, 6, 16, 22, 23, 26, 28, 31, 37, 40, 41, 42, 44, 45, 49])
cnt1 = [12, 33]
cnt2 = [21, 27]
dpos = [11, 7, 48, 30, 47, 19, 50, 18]
dneg = [20, 14, 0, 24, 46, 10, 34, 25]
sh1 = [32, 1, 13, 35]   # gated by u36, from u11 (pos) and u20 (neg)
sh2 = [8, 29, 9, 17]    # gated by u21 (cnt2), from u7 (pos d1) and u14 (neg d1)
sh3 = [15, 38, 43, 51]  # gated by u12 (cnt1), from u50 (pos d6) and u34 (neg d6)
readout = [39, 3]       # gated by auto, from u18 (pos d7) and u25 (neg d7)

all_listed = clock + auto + cnt1 + cnt2 + dpos + dneg + sh1 + sh2 + sh3 + readout
assert sorted(all_listed) == list(range(52)), f"Mismatch: {set(range(52)) ^ set(all_listed)}"
print("All 52 units accounted for!")

# Compute canonical scales d[i] (powers of 2) for each group:
d = {}
# Clock: u2 has b=0.125 -> d[2]=0.125 so h_tilde[2]=1 for t>=1
d[2] = 0.125
# u36 has b=0.0625, W[36,2]=-0.5 -> -0.5*0.125 = -0.0625 -> d[36]=0.0625
d[36] = 0.0625

# Automaton: each unit has U[:,0] and U[:,1] nonzero with equal magnitude!
# Let's check |U[i,0]| for each automaton unit.
for i in auto:
    assert abs(Um[i, 0]) == abs(Um[i, 1]) and Um[i, 0] != 0
    # In canonical automaton, U_tilde is probably +-1 or +-0.5. Let's inspect b[i] / |U[i,0]| first!
    print(f"auto u{i:02d}: U=({Um[i,0]:g}, {Um[i,1]:g}), b={bm[i]:g}, b/|U0|={bm[i]/abs(Um[i,0]):g}, V0={Vm[0,i]:g}, V0*|U0|={Vm[0,i]*abs(Um[i,0]):g}")
