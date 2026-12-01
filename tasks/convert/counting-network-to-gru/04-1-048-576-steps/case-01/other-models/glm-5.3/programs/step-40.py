# WHY: The two channels interact through units 11, 12, 17, 22, 32 — a shared cross-channel automaton.
# New approach: treat the whole sign-system as a finite-state machine over the pair (s,x1) inputs and
# find its state space by simulation: collect all distinct "sign-system" hidden sub-vectors and see
# how many distinct states exist and their transitions. Sign-system units: 4,8,11,12,16,17,22,23,25,
# 29,31,35,39,40,45,46,32 (all units that respond to signs).
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
SIGN = [4,8,11,12,16,17,22,23,25,29,31,32,35,39,40,45,46,20,21,30,33,36,42,43,41,24,19,47,26,1,14,15]
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        h = np.maximum(W @ hp + U @ np.array([s, t, a]) + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def canon(h):
    # sign-system state: indicator vector of sign units (exclude counters n(32) and rare(1), and delay units)
    key = []
    for u in [4,8,11,12,16,17,22,23,25,29,31,35,39,40,45,46]:
        key.append(round(h[u], 8))
    return tuple(key)
rng = np.random.default_rng(5)
states = {}
trans = {}
for r in range(30):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(200)]
    hs = run(xs)
    for t in range(1, len(xs)+1):
        st = canon(hs[t-1])
        states.setdefault(st, 0); states[st] += 1
        if t >= 2:
            inp = (xs[t-1][0], xs[t-1][1])
            trans[(canon(hs[t-2]), inp)] = st
print("distinct sign-states:", len(states))
for st, cnt in sorted(states.items(), key=lambda kv: -kv[1])[:25]:
    print(st, cnt)
print("transitions:", len(trans))
# check determinism of (state, input) -> next state
from collections import defaultdict
d = defaultdict(set)
for (st, inp), ns in trans.items():
    d[(st, inp)].add(ns)
multi = [(k, v) for k, v in d.items() if len(v) > 1]
print("non-deterministic (state,input) pairs:", len(multi))
for k, v in multi[:8]: print(k, "->", v)
