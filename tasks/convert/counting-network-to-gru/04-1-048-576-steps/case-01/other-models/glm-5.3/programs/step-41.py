# WHY: Extract the exact 16-state automaton transition table (state x input -> next state), the
# counter increment rule dn, and check the de Bruijn/shift-register hypothesis (state = last 2 sign
# pairs). Also extract event (n=55) behavior and decade/alarm dynamics over long runs.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
SU = [4,8,11,12,16,17,22,23,25,29,31,35,39,40,45,46]
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def sid(h):
    for k, u in enumerate(SU):
        if h[u] > 1e-9: return k
    return -1
rng = np.random.default_rng(5)
trans = {}; dn_tab = {}
for r in range(30):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(300)]
    hs = run(xs)
    for t in range(2, len(xs)+1):
        s0, s1 = int(xs[t-1][0]), int(xs[t-1][1])
        cur, nxt = sid(hs[t-2]), sid(hs[t-1])
        trans[(cur, s0, s1)] = nxt
        dn = hs[t-1][32] - hs[t-2][32]
        dn_tab[(cur, s0, s1)] = dn
print("transition table (state, s, x1) -> next state:")
names16 = ['M(u4)','S1(u8)','P(u11)','a(u12)','N(u16)','A7(u17)','A1(u22)','A2(u23)','A3(u25)','B(u29)','A5(u31)','A4(u35)','A8(u39)','A6(u40)','C(u45)','Q(u46)']
for cur in range(16):
    row = []
    for (s0, s1) in [(1,1),(1,-1),(-1,1),(-1,-1)]:
        row.append(names16[trans[(cur, s0, s1)]])
    print(f"{names16[cur]:10s} | " + " | ".join(f"{(1,1) if (s0,s1)==(1,1) else (1,-1) if (s0,s1)==(1,-1) else (-1,1) if (s0,s1)==(-1,1) else (-1,-1)}:{r}" for r in row))
print()
print("dn table:")
for cur in range(16):
    row = [dn_tab[(cur, s0, s1)] for (s0, s1) in [(1,1),(1,-1),(-1,1),(-1,-1)]]
    print(f"{names16[cur]:10s} | {row}")
# de Bruijn hypothesis: is state = (s_{t-1}, x1_{t-1}, s_{t-2}, x1_{t-2})?
print()
print("check state vs last two sign pairs:")
rng = np.random.default_rng(9)
ok = 0; bad = 0
m = {}
for r in range(20):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(100)]
    hs = run(xs)
    for t in range(3, len(xs)+1):
        key = ((int(xs[t-2][0]), int(xs[t-2][1])), (int(xs[t-3][0]), int(xs[t-3][1])))
        st = sid(hs[t-1])
        if key in m:
            if m[key] != st: bad += 1
        else: m[key] = st
print("de Bruijn (last 2 pairs) consistency: conflicts =", bad, "distinct pair->state:", len(m))
for k, v in sorted(m.items()): print(" ", k, "->", names16[v])
