# WHY: Correlate the counter increment dn with the full sign history: print a long random trace with
# s, x1, dn, n, a, m2 and the pending-state indicators, looking for run-length / pattern structure.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def I(v): return 1.0 if v > 1e-12 else 0.0
rng = np.random.default_rng(11)
xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(60)]
hs = run(xs)
print("t: s x1 | P M Q N a m2 n dn | A1 A2 A3 A4 A5 A6 A7 A8 B C")
for t in range(1, 61):
    h = hs[t-1]
    P,M,Q,N = I(h[11]), I(h[4]), I(h[46]), I(h[16])
    A = (I(h[22]), I(h[23]), I(h[25]), I(h[35]), I(h[31]), I(h[40]), I(h[17]), I(h[39]))
    B, C = I(h[29]), I(h[45])
    n = h[32]; dn = n - (hs[t-2][32] if t >= 2 else 0)
    print(f"{t:2d}: {xs[t-1][0]:+.0f} {xs[t-1][1]:+.0f} | {P} {M} {Q} {N} {h[12]/16:.0f} {h[8]/8:.0f} {n:3.0f} {dn:+3.0f} | {A} {B} {C}")
