# WHY: Analyze the dumped source state: identify per-unit value sets, piecewise-linear relations,
# delay-line propagation, register/accumulator behavior, and how outputs depend on units.
import numpy as np
d = np.load('/work/pass_1.npz')
X = np.load('/work/p2.npy')
H = d['source__state']  # [16,256,48]
Y = d['source__outputs']  # [16,256,4]
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
print("per-unit distinct value counts and ranges over all probes:")
for u in range(48):
    v = H[:,:,u].ravel()
    uq = np.unique(np.round(v, 9))
    print(f"u{u:2d}: nuniq={len(uq):5d} min={v.min():+.6g} max={v.max():+.6g} vals(up to 8)={uq[:8]}")
print()
# outputs over time for a few probes
for nm in ['c11','c1m','cm1','cmm','alts','altt','ip','ap']:
    i = names.index(nm)
    print(f"--- {nm} y[0:6]:", np.round(Y[i,:6], 6).tolist())
    print(f"    y[128:132]:", np.round(Y[i,128:132], 6).tolist())
