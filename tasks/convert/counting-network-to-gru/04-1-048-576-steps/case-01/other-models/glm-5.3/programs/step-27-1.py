# WHY: Build an exact reference simulator of the source from the weights (h_t = relu(W h + U x + b))
# and check it reproduces the EXECUTE dump exactly. Then extract from it the interpreted quantities
# (indicators, counters, registers, delay line) to finish the semantic decoding.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
z = np.load('/work/_public.npz'); W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
maxerr = 0.0
for i in range(16):
    hp = np.zeros(48)
    for t in range(1, X.shape[1]+1):
        hnew = np.maximum(W @ hp + U @ X[i,t-1] + b, 0.0)
        maxerr = max(maxerr, np.abs(hnew - H[i,t-1]).max())
        hp = H[i,t-1]  # follow dump to avoid drift
print("max |sim - dump| over all steps/units:", maxerr)
# quick interpreted extraction for rndA: indicators and counters
def ind(v): return 1.0 if v > 0 else 0.0
i = names.index('rndA')
print("t: s x1 | P M Q N | a m2 n R | A1..A8 B C | D4 D3 D2")
for t in range(1, 30):
    h = H[i,t-1]
    P,M,Q,N = ind(h[11]), ind(h[4]), ind(h[46]), ind(h[16])
    a, m2, n, R = h[12]/16, h[8]/8, h[32], ind(h[1])
    A = (ind(h[22]), ind(h[23]), ind(h[25]), ind(h[35]), ind(h[31]), ind(h[40]), ind(h[17]), ind(h[39]))
    B, C = ind(h[29]), ind(h[45])
    print(f"{t:3d}: {X[i,t-1,0]:+.0f} {X[i,t-1,1]:+.0f} | {P} {M} {Q} {N} | {a} {m2} {n} {R} | {A} {B} {C}")
