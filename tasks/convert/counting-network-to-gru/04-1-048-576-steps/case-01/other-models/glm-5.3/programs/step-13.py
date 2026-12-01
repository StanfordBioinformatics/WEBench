# WHY: Verify delay-line formulas on the dump and print scaled integer trajectories of the
# automaton/counter units on random-sign probes (a=0) to decode the sign automaton exactly.
import numpy as np
d = np.load('/work/pass_1.npz')
X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
# verify delay chain formulas on all probes: h27(t) = P(t-4), h0(t)=16P(t-5), h36, h42, h5, h28
def P(a): return np.maximum(-a, 0)
ok = True
for i, nm in enumerate(names):
    a = X[i,:,2]
    T = len(a)
    for t in range(1, T+1):
        p4 = P(a[t-5]) if t-5 >= 1 else 0.0
        p5 = P(a[t-6]) if t-6 >= 1 else 0.0
        if abs(H[i,t-1,27] - p4) > 1e-12: ok=False; print("h27 mismatch", nm, t)
        if abs(H[i,t-1,0] - 16*p5) > 1e-12: ok=False; print("h0 mismatch", nm, t)
    # registers
    n1 = max(a[0],0); p1 = max(-a[0],0)
    for t in range(3, T+1):
        if abs(H[i,t-1,36] - n1/2) > 1e-12: ok=False; print("h36 mismatch", nm, t)
        if abs(H[i,t-1,42] - 8*p1) > 1e-12: ok=False; print("h42 mismatch", nm, t)
    if abs(H[i,1,5] - 8*n1) > 1e-12: ok=False; print("h5(2) mismatch", nm)
    if abs(H[i,1,28] - p1) > 1e-12: ok=False; print("h28(2) mismatch", nm)
    for t in range(3, T+1):
        if H[i,t-1,28] != 0: ok=False; print("h28 nonzero t>=3", nm, t)
print("delay-chain formulas verified:", ok)
# automaton trajectories for rndA
for nm in ['rndA','rndB','ip','ap']:
    i = names.index(nm)
    print("="*40, nm)
    print("t: s t | h11 h12/16 4h17 4h35 h39/16 16h40 h45/8 | h4/2 h8/8 8h22 8h23 4h25 16h31 | h32 16h16 16h46 h29/16 | h1 h30 h47")
    for t in range(1, 41):
        h = H[i,t-1]
        row = (h[11], h[12]/16, 4*h[17], 4*h[35], h[39]/16, 16*h[40], h[45]/8,
               h[4]/2, h[8]/8, 8*h[22], 8*h[23], 4*h[25], 16*h[31],
               h[32], 16*h[16], 16*h[46], h[29]/16, 16*h[1], h[30]/16, h[47])
        print(f"{t:3d}: {X[i,t-1,0]:+.0f} {X[i,t-1,1]:+.0f} | " + " ".join(f"{v:5.1f}" for v in row))
