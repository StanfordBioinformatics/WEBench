# WHY: Using the verified exact local simulator of the source (weights only), explore the automaton:
# run designed sign sequences (x2=0) and print the interpreted state (indicators/counters) per step,
# to decode the transition rule of the finite automaton, the counter n increment rule, and the
# rare-event/decade behavior. This is analysis of the task's specification (running the network's
# defining equations is the source of truth for the conversion; no fitting).
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    """xs: list of (s,t,a). returns list of h."""
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        x = np.array([s, t, a])
        h = np.maximum(W @ hp + U @ x + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def ind(v): return 1 if v > 1e-12 else 0
def show(hs, xs, tmax=40, full=True):
    print(" t: s x1 | P M Q N | a m2' n | A1 A2 A3 A4 A5 A6 A7 A8 | B C | y3")
    for t, (h, (s, tt, a)) in enumerate(zip(hs, xs), 1):
        if t > tmax: break
        P,M,Q,N = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        A = (ind(h[22]), ind(h[23]), ind(h[25]), ind(h[35]), ind(h[31]), ind(h[40]), ind(h[17]), ind(h[39]))
        B, C = ind(h[29]), ind(h[45])
        y3 = (V[3] @ h + c[3])
        print(f"{t:3d}: {s:+.0f} {tt:+.0f} | {P} {M} {Q} {N} | {h[12]/16:.0f} {h[8]/8:.0f} {h[32]:.0f} | {A} | {B} {C} | {y3}")
# walk through all 4 sign combos repeatedly
for pat in [ [(1,1)]*20, [(1,-1)]*20, [(-1,1)]*20, [(-1,-1)]*20 ]:
    xs = [(s, t, 0.0) for (s, t) in pat]
    print("="*20, pat[0])
    show(run(xs), xs, tmax=14)
# alternating patterns
for pat in [ [(1,1),(-1,-1)]*10, [(1,-1),(-1,1)]*10, [(1,1),(1,-1)]*10, [(1,1),(-1,1)]*10 ]:
    xs = [(s, t, 0.0) for (s, t) in pat]
    print("="*20, pat[:2])
    show(run(xs), xs, tmax=14)
