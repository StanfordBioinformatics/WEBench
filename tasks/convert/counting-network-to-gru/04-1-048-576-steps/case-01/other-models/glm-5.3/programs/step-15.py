# WHY: Systematically extract 16 indicator series and all counter/analog units from the EXECUTE dump,
# verify exact integer update rules derived from the weights (event-type offsets + trigger sums),
# locate h1 (rare event) firing steps, and dump the automaton state at those steps.
import numpy as np
d = np.load('/work/pass_1.npz'); X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
# indicator scalings: a_u = k_u * h_u
K = {11:1.0, 4:0.5, 25:4.0, 31:16.0, 17:4.0, 40:16.0, 23:8.0, 29:1/16.0,
     12:1/16.0, 8:1/8.0, 16:16.0, 35:4.0, 22:8.0, 45:1/8.0, 39:1/16.0, 46:16.0}
# verify each indicator is 0/1 (or small integer) in dumps
for u, k in K.items():
    v = np.round(H[:,:,u]*k, 6)
    print(f"a{u}: uniq={np.unique(v)}")
# which probes/steps have h1>0, h30>0, h47>0?
for u in [1, 30, 47, 32, 14, 15, 33, 26, 41, 43, 19, 24]:
    for i, nm in enumerate(names):
        v = H[i,:,u]
        if np.any(v > 1e-9):
            ts = np.nonzero(v > 1e-9)[0] + 1
            print(f"h{u} > 0 in {nm}: steps {ts[:20]}{'...' if len(ts)>20 else ''} vals {np.round(v[ts-1][:8],5)}")
