# WHY: Print the transition table cleanly (fix label bug) and get the exact semantics of each state:
# the automaton looks like two interleaved "ping-pong" 4-cycles. Reconstruct it precisely and then
# compute the derived rules (dn events, A2-with-(-1,1) reset = "event"), plus the exact y3/y0/y1/y2
# dependence on state, n, R. Then compute the GRU implementation plan.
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
        trans[(sid(hs[t-2]), s0, s1)] = sid(hs[t-1])
        dn_tab[(sid(hs[t-2]), s0, s1)] = hs[t-1][32] - hs[t-2][32]
labels = ['M','S1','P','a','N','A7','A1','A2','A3','B','A5','A4','A8','A6','C','Q']
print("state | (s,x1)=(1,1) (1,-1) (-1,1) (-1,-1) -> next ; dn")
for cur in range(16):
    row = [labels[trans[(cur, s0, s1)]] for (s0, s1) in [(1,1),(1,-1),(-1,1),(-1,-1)]]
    dnr = [dn_tab[(cur, s0, s1)] for (s0, s1) in [(1,1),(1,-1),(-1,1),(-1,-1)]]
    print(f"{labels[cur]:3s} | " + " ".join(f"{r:>3s}" for r in row) + "  dn=" + str(dnr))
# derive the underlying rule: state is one of 16 "pending pattern" indicators. Guess:
# the automaton tracks the pair (s,x1) at the previous step AND a parity/phase.
# Check: does next state depend only on (cur, s, x1)? yes (0 conflicts). Print state as function of history:
# find for each state the set of (s_{t-1},x1_{t-1},s_t,x1_t) that lead to it.
rng = np.random.default_rng(13)
hist = {}
for r in range(20):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(60)]
    hs = run(xs)
    for t in range(2, len(xs)+1):
        prev = (int(xs[t-2][0]), int(xs[t-2][1]))
        cur = (int(xs[t-1][0]), int(xs[t-1][1]))
        st = sid(hs[t-1])
        hist.setdefault((prev, cur), set()).add(st)
print("\n(prev pair, cur pair) -> states:")
for k in sorted(hist):
    print(k, "->", [labels[s] for s in hist[k]])
