# WHY: Determine exact lags: h18[t]=16*pos(t-d)?, h25[t]=8*neg(t-d)?, h39 rule, h43/h15/h51/h38 register rules; verify against dumps exactly.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
h18 = H[:,:,18]; h25 = H[:,:,25]; h39 = H[:,:,39]; h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]
for d in range(0,14):
    e1 = np.abs(h18 - 16*tap(pos,d)).max()
    e2 = np.abs(h25 - 8*tap(neg,d)).max()
    print("lag %2d: |h18-16pos|=%-10g |h25-8neg|=%-10g" % (d, e1, e2))
# h39 = relu(h18[t-1] - 16*(q31+q44)[t-1])?
wires = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
qD = H[:,:,31]/2 + H[:,:,44]/2
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
print("h39 = relu(h18[t-1]-16 qD[t-1]) err:", np.abs(h39 - np.maximum(shift(h18)-16*shift(qD),0)).max())
print("h43 = relu(4P[t-1] + 4*neg(lag?)[t-1] - 4):")
P = H[:,:,12]/2
for d in range(0,14):
    cand = np.maximum(4*shift(P) + 4*shift(tap(neg,d)) - 4, 0)
    e = np.abs(h43 - cand).max()
    if e < 1e-9: print("   EXACT neg lag", d)
for d in range(0,14):
    cand = np.maximum(0.25*shift(P) + 0.015625*shift(16*tap(pos,d)) - 0.25, 0)
    e = np.abs(h15 - cand).max()
    if e < 1e-9: print("   h15 EXACT pos lag", d)
# h51 = relu(-8*h12[t-1] + 4*h43[t-1] + h51[t-1])
cand51 = np.maximum(-8*shift(H[:,:,12]) + 4*shift(h43) + shift(h51), 0)
print("h51 rule err:", np.abs(h51 - cand51).max())
cand38 = np.maximum(-4*shift(H[:,:,12]) + 32*shift(h15) + shift(h38), 0)
print("h38 rule err:", np.abs(h38 - cand38).max())
