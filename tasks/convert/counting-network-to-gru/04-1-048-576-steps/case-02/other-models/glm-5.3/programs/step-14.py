# WHY: Around each u12 pulse, print the exact values of the cascade units to determine the precise update timing of registers (u43, u15, u51, u38, u27) and their effect on outputs.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']; Y = d['source__outputs']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
pulses = []
for s in range(k):
    for t in range(T):
        if H[s,t,12] != 0: pulses.append((s,t))
print("pulses (seq,tidx):", pulses)
units = [12,33,27,43,34,25,15,50,18,51,38,39,3]
for (s,t) in pulses:
    print("=== pulse seq %d idx %d (label t=%d)" % (s,t,t+1))
    print("   x2 around: t-9..t+1:", " ".join("%+.3f"%X[s,tt,2] for tt in range(max(0,t-9),t+2)))
    for u in units:
        print("   u%-2d t-2..t+2: %s" % (u, " ".join("%g"%(H[s,tt,u] if 0<=tt<T else -1) for tt in range(t-2,t+3))))
    print("   y0..y3 at t-2..t+2:")
    for tt in range(t-2,t+3):
        if 0<=tt<T: print("      label %d: %s" % (tt+1, np.array2string(Y[s,tt], precision=6)))
