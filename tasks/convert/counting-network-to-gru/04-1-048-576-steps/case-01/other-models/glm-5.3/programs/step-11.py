# WHY: Print per-step unit trajectories for selected probes to decode exact semantics of the
# delay line (u9/u18/u34/u10/u3/u44...), counters (u32, u30, u42, u43, u41, u46...), and gates.
import numpy as np
d = np.load('/work/pass_1.npz')
X = np.load('/work/p2.npy')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
grp1 = [9,18,34,10,3,44,37,6,7,38,0,26]           # x2 chain? (delay)
grp2 = [22,23,25,31,16,40,46,17,35]              # sign-driven gates
grp3 = [4,8,12,11,13,2,29,39]                    # counter/drive
grp4 = [1,32,30,33,36,5,28,42,43,41,24,19,47,20,27]
for nm in ['rnx2','altA','spkP5','negrun','reg2t']:
    i = names.index(nm)
    print("="*30, nm, "x2 head:", X[i,:8,2].tolist())
    for grp,(t0,t1) in [(grp1,(1,14)),(grp2,(1,10)),(grp3,(1,10)),(grp4,(1,20))]:
        print(f" units {grp} t={t0}..{t1}:")
        for t in range(t0,t1+1):
            print(f"  t={t:3d}:", " ".join(f"{H[i,t-1,u]:+.4g}" for u in grp))
    print(" y head:", np.round(Y[i,:12],4).tolist())
    print(" y[20:24]:", np.round(Y[i,20:24],4).tolist(), " y[100:104]:", np.round(Y[i,100:104],4).tolist())
