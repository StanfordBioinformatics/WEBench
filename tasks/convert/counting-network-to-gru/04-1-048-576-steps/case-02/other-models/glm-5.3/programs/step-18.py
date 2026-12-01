# WHY: Authoritative check: verify outputs = V h + c from the dump; and for every unit print W row, b, U row, and dump statistics (min/max/unique), to resolve hand-transcription errors.
import numpy as np
z = np.load('/work/_public.npz'); W,U,b,V,c = z['W'],z['U'],z['b'],z['V'],z['c']
d = np.load('/work/pass_1.npz'); H = d['source__state']; Y = d['source__outputs']
X = np.load('/work/inputs_rand8x512.npy')
k,T,n = H.shape
pred_y = np.einsum('oj,ktj->kto', V, H) + c
print("outputs == V h + c ? max err:", np.abs(pred_y - Y).max())
print("=== per unit ===")
for i in range(n):
    vals = H[:,:,i]
    nu = len(np.unique(vals))
    r = [(int(j), float(W[i,j])) for j in np.nonzero(W[i])[0]]
    print("u%-2d b=%-8g U=%-22s dump[min=%.6g,max=%.6g,nu=%d] reads=%s" % (i, b[i], np.array2string(U[i],precision=6), vals.min(), vals.max(), nu, r))
print()
print("seq0 idx185: out2 =", Y[0,185,2], " V2.h =", pred_y[0,185,2])
for u in [1,2,11,13,32,35,36,20,14,0,24,46,10,34,25,43,15,50,18]:
    print("  u%-2d = %.8g" % (u, H[0,185,u]))
