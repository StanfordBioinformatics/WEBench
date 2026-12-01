# WHY: Test hypothesis: the state includes two 3-level pending counters (a on channel0 via units
# 12/8 = "high/low", and m2 on channel1 via units 17/35+40) that hold which sign-pair pattern is
# pending. Enumerate the full state including n mod-something. Since exact semantics are getting
# complex, take a different approach: derive the exact low-level automaton for each channel
# separately (they decouple), by tabulating (input history per channel) -> hidden units per channel.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def I(v): return 1.0 if v > 1e-12 else 0.0
# Channel-0-side units: inputs s only. Which units never receive x1 or a?
# From U: units reading only x0: 4 (-1,1,0), 45 (-4,4,0)? 45 reads (s - t) so both. Let's group by U pattern:
units_by_U = {}
for u in range(48):
    key = tuple(U[u])
    units_by_U.setdefault(key, []).append(u)
print("units by U pattern:")
for k, v in units_by_U.items(): print(" ", k, v)
# run channel-0-only sequences (x1=+1 const, a=0) and see which units vary
rng = np.random.default_rng(3)
xs0 = [(rng.choice([-1.0,1.0]), 1.0, 0.0) for _ in range(80)]
hs = run(xs0)
print("\nchannel-0-varied run (x1=+1 fixed): units that ever fire:")
fired = set()
for h in hs:
    fired |= set(np.nonzero(h)[0].tolist())
print(sorted(fired))
# channel-1-only (x0=+1 const)
xs1 = [(1.0, rng.choice([-1.0,1.0]), 0.0) for _ in range(80)]
hs = run(xs1)
fired1 = set()
for h in hs: fired1 |= set(np.nonzero(h)[0].tolist())
print("x0=+1 fixed: units that ever fire:", sorted(fired1))
# intersection of "sign units" that fire in both
print("common:", sorted(fired & fired1))
