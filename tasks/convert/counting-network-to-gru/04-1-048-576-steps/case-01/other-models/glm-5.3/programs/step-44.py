# WHY: Verify: (1) dn = +1 iff new state in {a,N,B,A4,A8,Q}; (2) the -55 reset occurs when state=A2
# and input=(-1,1) (with n=55?); (3) extract exact y3 as function of (state, n, R, x2-history) via
# the read-out formula; (4) check the R (u1) event and post-55 decade (u30) semantics over long runs.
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
INC = {3,4,9,11,12,15}  # a,N,B,A4,A8,Q
rng = np.random.default_rng(21)
bad = 0; reset_cases = []
for r in range(20):
    xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(400)]
    hs = run(xs)
    for t in range(2, len(xs)+1):
        s1 = sid(hs[t-1])
        dn = hs[t-1][32] - hs[t-2][32]
        exp = 1 if s1 in INC else 0
        if dn == -55:
            reset_cases.append((t, s1, int(xs[t-1][0]), int(xs[t-1][1]), hs[t-2][32]))
        elif dn != exp:
            bad += 1
print("dn mismatches:", bad)
print("reset cases (t, new_state, s, x1, n_prev):", reset_cases[:10])
# long run: check u1 (R), u30, u47, u33, u26 semantics
rng = np.random.default_rng(33)
xs = [(rng.choice([-1.0,1.0]), rng.choice([-1.0,1.0]), 0.0) for _ in range(3000)]
hs = run(xs)
n_arr = np.array([h[32] for h in hs])
R_arr = np.array([h[1] for h in hs])
d30 = np.array([h[30] for h in hs])
print("n range:", n_arr.min(), n_arr.max(), "R>0 steps:", np.nonzero(R_arr)[0][:10]+1)
print("n at R steps:", n_arr[R_arr>0][:10])
print("u30 max:", d30.max(), "u30>0 count:", (d30>0).sum())
# check u30 == 16*(n//10 - something)? print n vs u30 co-evolution
for t in list(np.nonzero(R_arr)[0][:3]) :
    print("around R step", t+1, "n:", n_arr[t-2:t+3], "u30:", d30[t-2:t+3])
# u30 relation: increments when?
prev30 = np.concatenate([[0], d30[:-1]])
inc30 = d30 - prev30
ts = np.nonzero(inc30 > 0)[0]
print("u30 increments at steps:", (ts+1)[:20])
print("n at those steps:", n_arr[ts][:20])
