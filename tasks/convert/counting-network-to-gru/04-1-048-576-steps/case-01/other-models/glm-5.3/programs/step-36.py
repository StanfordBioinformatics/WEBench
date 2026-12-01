# WHY: Find two steps with same extracted state + same input but different next triggers, and print
# the full previous hidden vectors to identify the missing state unit(s).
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
# step 22 vs 33: both state (0,0,0,0), input (-1,-1); step22 triggers A3, step33 triggers nothing
for t in [22, 33, 5, 35]:
    h = hs[t-2]  # state at t-1 (input at t)
    nz = {int(u): round(float(h[u]), 6) for u in range(48) if h[u] > 1e-12}
    print(f"state before step {t} (input {xs[t-1][:2]}):", nz)
print()
# dump the five channels' low-level units: which differ?
for t in [22, 33]:
    h = hs[t-2]
    print(f"--- before step {t}: full vector:")
    print(np.array2string(h, precision=6, max_line_width=200))
