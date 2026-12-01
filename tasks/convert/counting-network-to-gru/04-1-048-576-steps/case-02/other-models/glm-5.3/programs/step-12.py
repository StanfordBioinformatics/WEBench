# WHY: Examine trajectories and jump times of the counter/register units (u51, u43, u38, u15, u12, u33, u27, u21, u29, u17) in the random-input dump to decode the gating mechanism.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']; Y = d['source__outputs']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
for u in [12,33,21,27,43,51,38,15,29,17,8,9,26,22,49,4,16,31,5,23,40,41,42,44,45,28,6,37,39,3]:
    vals, cnts = np.unique(H[:,:,u], return_counts=True)
    print("u%-2d nuniq=%3d min=%-10.5g max=%-10.5g  top vals: %s" % (u, len(vals), vals.min(), vals.max(), " ".join("%g:%g"%(v,c) for v,c in zip(vals[np.argsort(-cnts)][:6], cnts[np.argsort(-cnts)][:6])))
# jump analysis for u51
print("\n=== u51 jumps (seq 0) ===")
prev = 0.0
for t in range(T):
    v = H[0,t,51]
    if v != prev:
        print("t=%3d u51: %.6f -> %.6f | u12[t-1]=%g u43[t-1]=%g u34[t-1]=%g u25[t-1]=%g u38[t]=%g" % (t+1, prev, v, H[0,t-1,12] if t>0 else 0, H[0,t-1,43] if t>0 else 0, H[0,t-1,34] if t>0 else 0, H[0,t-1,25] if t>0 else 0, H[0,t,38]))
        prev = v
print("\n=== u38 jumps (seq 0) ===")
prev = 0.0
for t in range(T):
    v = H[0,t,38]
    if v != prev:
        print("t=%3d u38: %.6f -> %.6f | u12[t-1]=%g u15[t-1]=%g u50[t-1]=%g u18[t]=%g" % (t+1, prev, v, H[0,t-1,12] if t>0 else 0, H[0,t-1,15] if t>0 else 0, H[0,t-1,50] if t>0 else 0, H[0,t,18]))
        prev = v
print("\n=== u12 nonzero times (seq 0, first 20) ===")
c=0
for t in range(T):
    if H[0,t,12] != 0:
        print("t=%3d u12=%g u33[t-1]=%g u33[t]=%g u22[t-1]=%g u49[t-1]=%g" % (t+1, H[0,t,12], H[0,t-1,33], H[0,t,33], H[0,t-1,22], H[0,t-1,49])); c+=1
        if c>=20: break
print("\nu12 nonzero count over all seqs:", (H[:,:,12]!=0).sum(), "of", H.shape[0]*H.shape[1])
