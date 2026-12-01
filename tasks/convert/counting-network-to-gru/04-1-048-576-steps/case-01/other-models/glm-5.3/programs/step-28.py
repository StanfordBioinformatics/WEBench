# WHY: Using the verified exact local simulator of the source (h_t = relu(W h + U x + b), weights only,
# checked earlier against the EXECUTE dump), run designed sign sequences (x2=0) and print the
# interpreted state per step to decode the automaton transition, counter n increment, and rare-event
# behavior. This is analysis of the task's specification (the defining equations), not fitting.
import numpy as np
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
def run(xs):
    hp = np.zeros(48); out = []
    for (s, t, a) in xs:
        x = np.array([s, t, a])
        h = np.maximum(W @ hp + U @ x + b, 0.0)
        out.append(h.copy()); hp = h
    return out
def ind(v): return 1 if v > 1e-12 else 0
def show(hs, xs, tmax=14, label=""):
    print("=== ", label)
    print(" t: s x1 | P M Q N | a m2' n | A1 A2 A3 A4 A5 A6 A7 A8 | B C | y3")
    for t, (h, (s, tt, a)) in enumerate(zip(hs, xs), 1):
        if t > tmax: break
        P,M,Q,N = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
        A = (ind(h[22]), ind(h[23]), ind(h[25]), ind(h[35]), ind(h[31]), ind(h[40]), ind(h[17]), ind(h[39]))
        B, C = ind(h[29]), ind(h[45])
        y3 = float(V[3] @ h + c[3])
        print(f"{t:3d}: {s:+.0f} {tt:+.0f} | {P} {M} {Q} {N} | {h[12]/16:.0f} {h[8]/8:.0f} {h[32]:.0f} | {A} | {B} {C} | {y3:.4g}")
for pat, lab in [ ([(1,1)]*20,"c(1,1)"), ([(1,-1)]*20,"c(1,-1)"), ([(-1,1)]*20,"c(-1,1)"), ([(-1,-1)]*20,"c(-1,-1)"),
                  ([(1,1),(-1,-1)]*10,"alt ip"), ([(1,-1),(-1,1)]*10,"alt anti"),
                  ([(1,1),(1,-1)]*10,"flip x1"), ([(1,1),(-1,1)]*10,"flip s"),
                  ([(1,1),(1,1),(1,-1),(-1,-1)]*8,"cycle4") ]:
    xs = [(s, t, 0.0) for (s, t) in pat]
    show(run(xs), xs, label=lab)
