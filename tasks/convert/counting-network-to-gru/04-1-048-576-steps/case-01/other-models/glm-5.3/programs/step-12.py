# WHY: Validate the dump against the weight arrays (y = V h + c), then print exact trajectories of the
# read-out units (u2, u13, u27, u0, u5, u36) and gate units for rnx2/altA to pin down the read-out
# gating and delay structure. Pure linear algebra on EXECUTE results.
import numpy as np
d = np.load('/work/pass_1.npz')
z = np.load('/work/_public.npz')
W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
Ypred = np.einsum('j n, k t n -> k t j', V, H) + c
print("max |Y - (V h + c)| =", np.abs(Y - Ypred).max())
i = names.index('rnx2')
print("rnx2 x2:", np.round(np.load('/work/p2.npy')[i,:,2], 6)[:10])
units = [2, 13, 27, 0, 5, 36, 11, 12, 17, 35, 39, 40, 45, 4, 8, 22, 23, 25, 31, 16, 46, 29, 32, 1, 30, 47, 26, 33, 14, 15, 10, 3, 44, 37, 9, 18, 34, 6, 7, 38]
for t in range(1, 11):
    vals = " ".join(f"u{u}={H[i,t-1,u]:+.6g}" for u in units)
    print(f"t={t:2d} {vals}")
print("y:", np.round(Y[i,:10], 6).tolist())
print()
i = names.index('altA')
print("altA x2:", np.round(np.load('/work/p2.npy')[i,:,2], 6)[:10])
for t in range(1, 11):
    vals = " ".join(f"u{u}={H[i,t-1,u]:+.6g}" for u in [2,13,27,0,36,11,12,17,35,39,40,45])
    print(f"t={t:2d} {vals}")
print("y:", np.round(Y[i,:10], 6).tolist())
