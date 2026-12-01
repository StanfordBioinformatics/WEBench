# WHY: Find first automaton mismatch and inspect context; check counter rule using wire from sim vs actual.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wire_sim = np.load('/work/wire_sim.npy')
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
actual = np.zeros((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wire_units[j]]/wscale[wire_units[j]] - 1) < 1e-12]
        actual[s,t] = on[0]
bad = np.argwhere(wire_sim != actual)
print("num mismatches:", len(bad), "first few:", bad[:5])
for (s,t) in bad[:6]:
    print("s%d t%d: sim=%s actual=%s  x=(%g,%g)" % (s,t,wnames[wire_sim[s,t]],wnames[actual[s,t]],X[s,t,0],X[s,t,1]))
    if t>0: print("   prev actual=%s, sim=%s, x=(%g,%g)" % (wnames[actual[s,t-1]],wnames[wire_sim[s,t-1]],X[s,t,0],X[s,t,1]))
# counter: maybe C[t] uses m[t] (same step) and C[t-1]
s4map = {4:2,5:.03125,6:1,16:4,22:4,23:0,26:0,28:4,31:0,37:2,40:.0625,41:.25,42:8,44:0,45:.125,49:2}
m = np.zeros((k,T))
for j,u in enumerate(wire_units): m += s4map[u]*(H[:,:,u]/wscale[u])
C = H[:,:,33]/0.0625; P = H[:,:,12]/2
def runsim(mmode):
    Csim = np.zeros((k,T)); Psim = np.zeros((k,T))
    for s in range(k):
        for t in range(1,T):
            mm = m[s,t] if mmode=='cur' else m[s,t-1]
            base = Csim[s,t-1] + mm - 139*Psim[s,t-1]
            Csim[s,t] = max(0.0, base); Psim[s,t] = max(0.0, base-138)
    return Csim, Psim
for mode in ['cur','prev']:
    Cs, Ps = runsim(mode)
    print("counter mode=%s: C err=%g P err=%g" % (mode, np.abs(Cs-C).max(), np.abs(Ps-P).max()))
# also try: P[t] depends on C[t-1]+m[t-1]-138; C[t] = P? maybe C resets to small value; print first C values where C small
print("C seq0 first 20:", C[0,:20])
print("P seq0 first 20:", P[0,:20])
print("m seq0 first 20:", m[0,:20])
