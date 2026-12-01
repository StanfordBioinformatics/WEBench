# WHY: The dn mismatches (4302) mean the increment set isn't exactly {a,N,B,A4,A8,Q}. Extract the exact
# dn rule as a function of (new state) alone over long runs, and check whether the R (u1) event fires
# exactly when n reaches 55 (and what happens after: n resets to 0, u30 += 16, and a cascade follows).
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
labels = ['M','S1','P','a','N','A7','A1','A2','A3','B','A5','A4','A8','A6','C','Q']
rng = np.random.default_rng(33)
xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(3000)]
hs = run(xs)
from collections import defaultdict
dn_by_state = defaultdict(set)
for t in range(2, len(xs)+1):
    s1 = sid(hs[t-1])
    dn = hs[t-1][32] - hs[t-2][32]
    dn_by_state[s1].add(dn)
for k in range(16):
    print(labels[k], sorted(dn_by_state[k]))
# n transitions: also check dn when n_prev=55 (reset) vs normal
# u30: increments by 16 at R steps +1. u30 = 16 * (number of past R events)?
Rsteps = [t for t in range(1, len(xs)+1) if hs[t-1][1] > 0]
print("R steps:", Rsteps[:12])
u30 = [hs[t-1][30] for t in Rsteps[:12]]
print("u30 at R steps:", u30)
# u30 before first R?
print("u30 before first R:", hs[Rsteps[0]-3][30], hs[Rsteps[0]-2][30])
# check u30 = 16*(count of R events strictly before t)
cnt = 0; ok = True
for t in range(1, len(xs)+1):
    exp = 16*cnt
    if abs(hs[t-1][30] - exp) > 1e-9: ok = False; print("u30 mismatch at", t, hs[t-1][30], exp); break
    if hs[t-1][1] > 0: cnt += 1
print("u30 == 16*(past R events):", ok)
# u30 also feeds u47 (b=-350, -176 self, 0.125 u30, 32 u1): check when u47 fires
u47 = [hs[t-1][47] for t in range(1, len(xs)+1)]
print("u47 nonzero steps:", [t for t in range(1, len(xs)+1) if u47[t-1] > 0][:10])
# and u33, u26, u14, u15, u36, u41, u43, u19, u24, u5, u28, u42 in long run
for u in [33, 26, 14, 15, 36, 41, 43, 19, 24, 5, 28, 42, 40, 39]:
    v = np.array([hs[t-1][u] for t in range(1, len(xs)+1)])
    nz = np.nonzero(v)[0]
    print(f"u{u}: nonzero count={len(nz)} first steps={(nz[:5]+1).tolist()} max={v.max() if len(v) else 0}")
