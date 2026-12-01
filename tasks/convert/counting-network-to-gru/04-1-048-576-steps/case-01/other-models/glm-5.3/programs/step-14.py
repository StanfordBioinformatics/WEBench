# WHY: Print exact per-step values of all relevant units for the four constant-sign probes.
# At t=1 all previous-state gates are 0, so h_u(1) = relu(U_u x + b_u) directly reveals each unit's
# input response; subsequent steps reveal gate semantics. Pure tabulation of EXECUTE results.
import numpy as np
d = np.load('/work/pass_1.npz')
H = d['source__state']; Y = d['source__outputs']
names = ['c11','c1m','cm1','cmm','alts','altt','ip','ap','rndA','rndB','spkP5','spkM5','altA','rnx2','reg2t','negrun']
rel = [1,2,4,5,8,11,12,13,14,15,16,17,22,23,25,27,28,29,31,32,35,36,39,40,42,45,46,0]
for nm in ['c11','c1m','cm1','cmm']:
    i = names.index(nm)
    print("="*30, nm, "y3:", Y[i,:8,3].tolist())
    hdr = "t  " + " ".join(f"{u:>9d}" for u in rel)
    print(hdr)
    for t in range(1, 13):
        print(f"{t:2d} " + " ".join(f"{H[i,t-1,u]:9.5g}" for u in rel))
