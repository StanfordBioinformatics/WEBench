# WHY: Print exact weight rows (units 1,2,11,13,32,35,36,20) and dumped trajectories to resolve the apparent contradiction about u36/u32.
import numpy as np
z = np.load('/work/_public.npz'); W,U,b,V,c = z['W'],z['U'],z['b'],z['V'],z['c']
d = np.load('/work/pass_1.npz'); H = d['source__state']
X = np.load('/work/inputs_rand8x512.npy')
print("b[36]=",repr(b[36])," W[36] nonzeros:", [(j,W[36,j]) for j in np.nonzero(W[36])[0]])
print("b[32]=",repr(b[32])," W[32] nonzeros:", [(j,W[32,j]) for j in np.nonzero(W[32])[0]])
print("b[2]=",repr(b[2])," W[2] nonzeros:", [(j,W[2,j]) for j in np.nonzero(W[2])[0]])
print("b[13]=",repr(b[13])," W[13] nonzeros:", [(j,W[13,j]) for j in np.nonzero(W[13])[0]])
print("b[35]=",repr(b[35])," W[35] nonzeros:", [(j,W[35,j]) for j in np.nonzero(W[35])[0]])
print("b[1]=",repr(b[1])," W[1] nonzeros:", [(j,W[1,j]) for j in np.nonzero(W[1])[0]])
print()
s=0
print("t, x2, u2, u36, u11, u32, u13, u35, u1, u20")
for t in range(0,30):
    print("%3d %+.3f %g %g %g %g %g %g %g %g" % (t+1, X[s,t,2], H[s,t,2], H[s,t,36], H[s,t,11], H[s,t,32], H[s,t,13], H[s,t,35], H[s,t,1], H[s,t,20]))
print("count u36==0.0625:", (np.abs(H[:,:,36]-0.0625)<1e-12).sum(), " u36==0:", (np.abs(H[:,:,36])<1e-12).sum())
print("count u32>0:", (H[:,:,32]>0).sum(), " u13>0:", (H[:,:,13]>0).sum())
