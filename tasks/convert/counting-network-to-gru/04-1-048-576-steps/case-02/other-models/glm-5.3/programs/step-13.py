# WHY: Examine trajectories and jump times of the counter/register units in the random-input dump to decode the gating mechanism.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']; Y = d['source__outputs']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
for u in [12,33,21,27,43,51,38,15,29,17,8,9,26,22,49,4,16,31,5,23,40,41,42,44,45,28,6,37,39,3]:
    vals, cnts = np.unique(H[:,:,u], return_counts=True)
    top = np.argsort(-cnts)[:6]
    s = " ".join("%g:%g"%(vals[i],cnts[i]) for i in top)
    print("u%-2d nuniq=%3d min=%-10.5g max=%-10.5g  top: %s" % (u, len(vals), vals.min(), vals.max(), s))
print()
print("=== u51 jumps (seq 0) ===")
prev = 0.0
for t in range(T):
    v = H[0,t,51]
    if v != prev:
        pm = lambda tt,uu: (H[0,tt,uu] if tt>=0 else 0.0)
        print("t=%3d u51: %.6f -> %.6f | u12=%g u43=%g u34=%g u25=%g u38=%g" % (t+1, prev, v, pm(t-1,12), pm(t-1,43), pm(t-1,34), pm(t-1,25), pm(t,38)))
        prev = v
print()
print("=== u38 jumps (seq 0) ===")
prev = 0.0
for t in range(T):
    v = H[0,t,38]
    if v != prev:
        pm = lambda tt,uu: (H[0,tt,uu] if tt>=0 else 0.0)
        print("t=%3d u38: %.6f -> %.6f | u12=%g u15=%g u50=%g u18=%g" % (t+1, prev, v, pm(t-1,12), pm(t-1,15), pm(t-1,50), pm(t,18)))
        prev = v
print()
print("=== u12 nonzero times (seq 0) ===")
c=0
for t in range(T):
    if H[0,t,12] != 0:
        pm = lambda tt,uu: (H[0,tt,uu] if tt>=0 else 0.0)
        print("t=%3d u12=%g u33prev=%g u33=%g u22=%g u49=%g" % (t+1, H[0,t,12], pm(t-1,33), H[0,t,33], pm(t-1,22), pm(t-1,49)))
        c+=1
        if c>=15: break
print("u12 nonzero count all seqs:", (H[:,:,12]!=0).sum(), "of", H.shape[0]*H.shape[1])
