# WHY: Find steps where h1, h32, h36, h13, h35 deviate from their defaults and print context, to resolve the u1/u32/u36 paradox.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
for s in range(k):
    ev = []
    for t in range(T):
        row = []
        if H[s,t,1] != (H[s,t-1,1] if t>0 else 0): row.append('h1=%g'%(H[s,t,1]))
        if H[s,t,32] != 0: row.append('h32=%g'%(H[s,t,32]))
        if H[s,t,36] != 0: row.append('h36=%g'%(H[s,t,36]))
        if H[s,t,13] != 0: row.append('h13=%g'%(H[s,t,13]))
        if H[s,t,35] != 0 and (t==0 or H[s,t-1,35]!=H[s,t,35]): row.append('h35=%g'%(H[s,t,35]))
        if row: ev.append((t, row))
    print("seq %d: %s" % (s, ev[:20]))
print()
print("h1 values overall:", np.unique(H[:,:,1]))
print("h35 values overall:", np.unique(H[:,:,35]))
print("h32 values overall:", np.unique(H[:,:,32]))
print("h13 values overall:", np.unique(H[:,:,13]))
print("h36 values overall:", np.unique(H[:,:,36]))
# where h1>0 in seq0, print window
s=0
ts = [t for t in range(T) if H[s,t,1] > 0]
print("seq0 h1>0 times:", ts[:10], "count", len(ts))
if ts:
    t0 = ts[0]
    for t in range(max(0,t0-3), min(T,t0+3)):
        print("  idx%d: x2=%+.4f h11=%g h32=%g h36=%g h1=%g h13=%g h35=%g h2=%g" % (t, X[s,t,2], H[s,t,11], H[s,t,32], H[s,t,36], H[s,t,1], H[s,t,13], H[s,t,35], H[s,t,2]))
