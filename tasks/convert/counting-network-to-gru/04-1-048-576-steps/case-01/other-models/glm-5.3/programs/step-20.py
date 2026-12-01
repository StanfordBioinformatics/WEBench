# WHY: Re-derive u22's exact firing rule from the WEIGHTS (u22 = relu(0.0625(s+t) + 2h16 - 0.03125*4
# + 0.0078125*h29 + 2*h46)) and verify against the dump; then print the raw (s,t,p,q) transition
# table for the true p/q definitions, with counter value n aligned.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
# u22 weights: reads 16:2, 21:-0.03125, 29:0.0078125, 46:2 ; b=0 ; U=0.0625,0.0625,0
def check22():
    bad = 0
    for i, nm in enumerate(names):
        T = X.shape[1]
        for t in range(2, T+1):
            h, hp = H[i,t-1], H[i,t-2]
            pre = 0.0625*(X[i,t-1,0]+X[i,t-1,1]) + 2*hp[16] - 0.03125*4 + 0.0078125*hp[29] + 2*hp[46]
            if abs(max(pre,0) - h[22]) > 1e-9: bad += 1
    print("u22 rule mismatches:", bad)
check22()
# So u22(t) = [2 h16(t-1) + 2 h46(t-1) >= 0.125 - eps], i.e. fires iff NOT(h16>0 and h46>0).
# similarly derive all trigger rules from weights symbolically and check
rules = {
 22: lambda st, sp, sx1: 0.0625*(st[0]+st[1]) + 2*sp[16] - 0.03125*st[4] + 0.0078125*sp[29] + 2*sp[46],
 23: lambda st, sp, sx1: 0.0625*(st[0]-st[1]) + 0.5*sp[35] + 0.0078125*sp[12] + 0.0078125*sp[39],
 25: lambda st, sp, sx1: -0.125*(st[0]+st[1]) + sp[11] + 4*sp[17] + 4*sp[40] + 0.03125*sp[45],
 31: lambda st, sp, sx1: 0.03125*(st[0]-st[1]) + 0.0625*sp[11] + 0.25*sp[17] + sp[40] + 0.0078125*sp[45],
 8:  lambda st, sp, sx1: 4*st[0] - 4*st[1] + 4*sp[4] + sp[8] + 64*sp[22] + 64*sp[23] + 32*sp[25] + 128*sp[31],
 12: lambda st, sp, sx1: 8*st[0] + 8*st[1] + 8*sp[4] + 2*sp[8] + 128*sp[22] + 128*sp[23] + 64*sp[25] + 256*sp[31],
 29: lambda st, sp, sx1: -8*st[0] + 8*st[1] - 16 + 4*sp[4] + 32*sp[22] + 32*sp[23] + 32*sp[25] + 64*sp[31] + 16*sp[35],
}
wait = None
print("derive rules from weights directly:")
import numpy as np
z = np.load('/work/_public.npz')
W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
for u in [22,23,25,31,8,12,29,17,35,40,39,16,46,11,4]:
    r = {int(j): W[u,j] for j in np.nonzero(W[u])[0]}
    print(f"u{u}: U={U[u]} b={b[u]} reads={r}")
# careful full check of the relu recurrence for ALL units against dump (this is a weight identity check)
bad = 0; badu = {}
for i, nm in enumerate(names):
    T = X.shape[1]
    hp = np.zeros(48)
    for t in range(1, T+1):
        pre = W @ hp + U @ X[i,t-1] + b
        hnew = np.maximum(pre, 0.0)
        hh = H[i,t-1]
        mm = np.abs(hnew - hh)
        if mm.max() > 1e-9:
            for u in np.nonzero(mm > 1e-9)[0]:
                badu.setdefault(u, 0); badu[u] += 1
        hp = hh
print("units with mismatch counts:", badu)
