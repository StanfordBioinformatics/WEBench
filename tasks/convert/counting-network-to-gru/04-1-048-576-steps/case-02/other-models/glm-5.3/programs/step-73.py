# WHY: Find R1's exact lag: at pulse steps, compare h43[τ+1] against neg at various lags.
import numpy as np
d = np.load('/work/pass_1.npz'); H = d['source__state']
X = np.load('/work/inputs_rand8x512.npy')
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
P = H[:,:,12]/2
k,T = P.shape
pulses = [(s,t) for s in range(k) for t in range(T) if P[s,t]>0]
for (s,t) in pulses[:8]:
    print("s%d pulse idx %d (step %d): h43[idx+1]=%g" % (s,t,t+1,H[s,t+1,43] if t+1<T else -1))
    for dl in range(0,12):
        v = 4*(neg[s,t-dl] if t-dl>=0 else 0.0)
        if abs(v - (H[s,t+1,43] if t+1<T else -1)) < 1e-9:
            print("    matches 4*neg[idx-%d] (input step %d)" % (dl, t-dl+1))
