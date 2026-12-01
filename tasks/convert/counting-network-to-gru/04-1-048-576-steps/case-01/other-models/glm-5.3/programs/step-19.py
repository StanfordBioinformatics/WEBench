# WHY: Test the hypothesis of two independent sign-side machines (channel-0 side with state p and
# indicators {11,4,22,25,31} + counters {12,8}; channel-1 side with state q and indicators {46,16,23,35,40}
# + counters {17,29,39}). For each side, extract the state sequence and next-state/e1 events from the
# dump, and tabulate (s_side, p_prev) -> p_new.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
def side(i, t, ch):
    h = H[i,t-1]
    if ch == 0: pos, neg = h[11] > 0, h[4] > 0
    else: pos, neg = h[46] > 0, h[16] > 0
    if pos: return 1
    if neg: return -1
    return 0
for ch in [0, 1]:
    print(f"=== side channel {ch} ===")
    tab = {}
    for i, nm in enumerate(names):
        T = X.shape[1]
        for t in range(1, T+1):
            s = X[i,t-1,ch]
            pp = side(i, t-1, ch) if t >= 2 else 0
            pn = side(i, t, ch)
            tab.setdefault((s, pp), set()).add(pn)
    for k in sorted(tab, key=lambda z:(z[0],z[1])):
        print(f" s={k[0]:+.0f} p_prev={k[1]:+d} -> {sorted(tab[k])}")
# check: gate indicators per side depend only on that side's sign? e.g. 22 (ch0) and 23 (ch1)?
# verify triggers: u22 fires (at t) iff u16(t-1)>0 (p=-1 side ch0)... let's check correlations
cnt = {}
for i, nm in enumerate(names):
    T = X.shape[1]
    for t in range(2, T+1):
        s0, s1 = X[i,t-1,0], X[i,t-1,1]
        h, hp = H[i,t-1], H[i,t-2]
        cnt.setdefault(('u22', s0, hp[4]>0), set()).add((h[22]>0, h[32]))
print("u22 fire vs (s0, u4_prev):", {k: sorted(v) for k, v in cnt.items()})
