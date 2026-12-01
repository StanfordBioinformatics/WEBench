# WHY: For the all-- sequence (pass_2 seq 1), compute the per-term contributions to each unit's preactivation from the DUMPED previous state, to find which terms I mis-transcribed.
import numpy as np
z = np.load('/work/_public.npz'); W,U,b,V,c = z['W'],z['U'],z['b'],z['V'],z['c']
d = np.load('/work/pass_2.npz'); H = d['source__state']
s = 1  # all--
for t in [0,1,2,3,5]:
    hprev = H[s,t] if t>0 else np.zeros(52)
    x = np.array([-1.,-1.,0.])
    for i in [33,49,31,4,16,23,5,45,40,41,42,22,28,36,32,1,12,21,27,38,51,39,3,43,15,13,35,26,6,37,44,2,20,14,11,7,48,30,47,19,50,18,10,46,24,0,34,25,29,17,9,8]:
        pre = W[i]@hprev + U[i]@x + b[i]
        if pre != 0 or hprev[i] != 0:
            terms = [(int(j), float(W[i,j]*hprev[j])) for j in np.nonzero(W[i])[0] if W[i,j]*hprev[j] != 0]
            print("t=%d u%-2d pre=%-12.6g h=%-10.5g terms=%s Upart=%g b=%g" % (t+1, i, pre, max(pre,0), terms, U[i]@x, b[i]))
    print("---")
