# WHY: Precise lag fitting: for each register, scan lags and coefficient forms exhaustively to find the exact rule; also verify out0's wire coefficients directly by regression per wire state (allowed: analysis of dumped states).
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
P = H[:,:,12]/2
# h15: try P at i-1, pos at various lags
for dl in range(4,10):
    e = np.abs(H[:,:,15]-np.maximum(0.25*shift(P)+tap(pos,dl)-0.25,0)).max()
    print("h15 pos lag %d: err %g" % (dl, e))
# h51: scan lags of P
for dl in range(0,4):
    e = np.abs(H[:,:,51]-np.maximum(4*shift(H[:,:,43])+shift(H[:,:,51])-8*shift(tap(P,dl)),0)).max()
    print("h51 P lag %d: err %g" % (dl, e))
# h38
for dl in range(0,4):
    e = np.abs(H[:,:,38]-np.maximum(32*shift(H[:,:,15])+shift(H[:,:,38])-4*shift(tap(P,dl)),0)).max()
    print("h38 P lag %d: err %g" % (dl, e))
# h27
for dl in range(0,4):
    e = np.abs(H[:,:,27]-shift(H[:,:,27])-8*shift(tap(P,dl))).max()
    print("h27 P lag %d: err %g" % (dl, e))
# out0: solve exact coefficients per wire state (one-hot) via lstsq on out0 + 1 - P - 8 h3
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
wire_sim = np.load('/work/wire_sim.npy')
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
onehot = np.zeros((k*T, 16))
for j in range(16): onehot[:,j] = (wire_sim[:,:,].ravel()==j)
tgt = (Y[:,:,0] + 1 - P - 8*H[:,:,3]).ravel()
A = onehot
sol, res, rank, sv = np.linalg.lstsq(A, tgt, rcond=None)
print("out0 wire coefficients (least squares):")
for j in range(16): print("  %-4s: %.6f" % (wnames[j], sol[j]))
pred = A@sol
print("out0 fit max err:", np.abs(pred-tgt).max())
# out3: same for the s4 part: tgt3 = Y3 - 0.5 - known terms
tgt3 = (Y[:,:,3] - 0.5 + 3*H[:,:,3] - 8*H[:,:,15] + 0.5*H[:,:,43] - 0.09375*H[:,:,39] - 0.25*H[:,:,38] + 0.125*H[:,:,51]).ravel()
sol3, _, _, _ = np.linalg.lstsq(onehot, tgt3, rcond=None)
print("out3 wire coefficients:")
for j in range(16): print("  %-4s: %.6f" % (wnames[j], sol3[j]))
pred3 = onehot@sol3
print("out3 fit max err:", np.abs(pred3-tgt3).max())
