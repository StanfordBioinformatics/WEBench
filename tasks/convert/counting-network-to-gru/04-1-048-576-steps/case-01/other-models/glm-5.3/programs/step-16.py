# WHY: Print exact nonzero hidden-unit patterns (labeled) per step for the sign-probes, plus outputs,
# to establish precisely which units fire and how y3 depends on them.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
for nm in ['c11','c1m','cm1','cmm','alts','altt','ip','ap']:
    i = names.index(nm)
    print("="*25, nm)
    for t in range(1, 9):
        h = H[i,t-1]
        nz = {int(u): float(h[u]) for u in np.nonzero(h)[0]}
        print(f" t={t} x=({X[i,t-1,0]:+.0f},{X[i,t-1,1]:+.0f}) h={nz}")
        print(f"      y={np.round(Y[i,t-1],6).tolist()}")
