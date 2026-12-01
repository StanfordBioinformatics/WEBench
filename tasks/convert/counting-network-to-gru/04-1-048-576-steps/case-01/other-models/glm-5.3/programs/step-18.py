# WHY: Tabulate (x_t[0], x_t[1], p_prev, q_prev, E, n) together with the next state (p,q) and y3
# from the dump, to pin down the automaton transition and the update/increment events exactly.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
# automaton states in our theory: B=(p,q), D=(p,0), A=(0,q), Z=(0,0). p,q in {-1,+1} theory values.
def state_of(i, t):  # returns (p, q) theory values at step t (1-based), from PREVIOUS indicators
    if t == 1: return (0, 0)
    h = H[i, t-2]  # state at t-1
    p = 1 if h[11] > 0 else (-1 if h[4] > 0 else 0)
    q = 1 if h[46] > 0 else (-1 if h[16] > 0 else 0)
    return (p, q)
def prev_state_of(i, t):
    if t <= 2: return (0, 0)
    return state_of(i, t-1)
# at t, current indicators reflect transition driven by (s,x1(t), p_prev, q_prev)
rows = {}
for i, nm in enumerate(names):
    for t in range(1, 201):
        s, tt = X[i,t-1,0], X[i,t-1,1]
        pp, qq = prev_state_of(i, t)   # state before this transition
        h = H[i,t-1]
        p_new = 1 if h[11] > 0 else (-1 if h[4] > 0 else 0)
        q_new = 1 if h[46] > 0 else (-1 if h[16] > 0 else 0)
        upd = 1 if (h[22] > 0 or h[23] > 0 or h[25] > 0 or h[31] > 0) else 0
        incr = h[32]
        rows.setdefault((s, tt, pp, qq), set()).add((p_new, q_new, upd, incr, float(Y[i,t-1,3])))
print("table: (s, x1, p_prev, q_prev) -> {(p_new,q_new,upd,incr_after,y3)}")
for k in sorted(rows, key=lambda z: (z[0], z[1], z[2], z[3])):
    print(k, "->", rows[k])
