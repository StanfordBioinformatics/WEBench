# WHY: Search for the minimal additional state variable: extend the key with indicator of each unit at
# t-1 (all 48 units) and see which single addition makes the table deterministic.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def I(v): return 1.0 if v > 1e-12 else 0.0
rng = np.random.default_rng(7)
data = []
for r in range(40):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(150)]
    hs = run(xs)
    for t in range(2, len(xs)+1):
        hp, h = hs[t-2], hs[t-1]
        data.append((xs, t, hp, h))
base = lambda hp: (I(hp[11]), I(hp[4]), I(hp[46]), I(hp[16]), hp[12]/16, hp[8]/8, I(hp[29]), I(hp[45]))
targets = lambda h: (I(h[11]), I(h[4]), I(h[46]), I(h[16]), h[12]/16, h[8]/8, h[32])
for extra in range(48):
    tab = {}; bad = 0
    for (xs, t, hp, h) in data:
        s, tt = xs[t-1][0], xs[t-1][1]
        key = base(hp) + (s, tt, I(hp[extra]))
        val = targets(h)
        if key in tab:
            if tab[key] != val: bad += 1
        else: tab[key] = val
    if bad == 0:
        print("RESOLVED by adding indicator of unit", extra)
# also try adding (s_{t-1}, x1_{t-1})
tab = {}; bad = 0
for (xs, t, hp, h) in data:
    s, tt = xs[t-1][0], xs[t-1][1]
    sp, tp = xs[t-2][0], xs[t-2][1]
    key = base(hp) + (s, tt, sp, tp, I(hp[32] >= 55))
    val = targets(h)
    if key in tab:
        if tab[key] != val: bad += 1
    else: tab[key] = val
print("with (s_prev, x1_prev) and n>=55 flag: conflicts =", bad)
