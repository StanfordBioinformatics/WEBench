# WHY: Verify h13/h35/h1/h32 exact formulas and finalize out2; also verify the counter rule C[t] = C[t-1] + m'(w[t-1]) - 139 P[t-1] with the full sim.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
x2s = X[:,:,2]
# hypothesis: h13[2] (dump idx 1... wait h13 nonzero at dump idx t=1 (second step) for seq 4
# h13[1] (dump) = relu(8 h20[0] + 8 h36[0] - 0.5); h20[0] = -x2(1)/16 if x2(1)<0 else 0
h20 = H[:,:,20]; h36 = H[:,:,36]
pred_h13 = np.maximum(8*h20 + 8*h36 - 0.5, 0)  # uses h20[t-1]! but dump idx here: h13[t] uses h20[t-1], h36[t-1]
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
pred_h13 = np.maximum(8*shift(h20) + 8*shift(h36) - 0.5, 0)
print("h13 err:", np.abs(H[:,:,13]-pred_h13).max())
h13 = H[:,:,13]
print("h13[1] seq4: %g, x2[0]=%g" % (h13[4,1], x2s[4,0]))
print("h20[0] seq4: %g" % h20[4,0])
# h13[1] = relu(8*h20[0] + 8*h36[0] - 0.5) = relu(8*(-x2(0)/16 if neg) + 0.5 - 0.5)
print("calc:", 8*h20[4,0]+8*h36[4,0]-0.5)
# h35 = relu(h13[t-1] + h35[t-1] - 8 h36[t-1]) -> saturates to h13 value
h35 = H[:,:,35]
pred_h35 = np.maximum(shift(h13) + shift(h35) - 8*shift(h36), 0)
print("h35 err:", np.abs(h35-pred_h35).max())
# out2 = 1 + 0.5 h1 - 4 h13 - 4 h15 - 0.125 h38 + 0.25 h43 + 0.0625 h51 + h32
out2_pred = 1 + 0.5*H[:,:,1] - 4*H[:,:,13] - 4*H[:,:,15] - 0.125*H[:,:,38] + 0.25*H[:,:,43] + 0.0625*H[:,:,51] + H[:,:,32]
print("out2 err:", np.abs(out2_pred - Y[:,:,2]).max())
# out3 verification (already 0 earlier with s4 terms); recheck with all terms
s4map = {'v4':2,'v5':.03125,'v6':1,'v16':4,'v22':4,'v23':0,'v26':0,'v28':4,'v31':0,'v37':2,'v40':.0625,'v41':.25,'v42':8,'v44':0,'v45':.125,'v49':2}
wire_sim = np.load('/work/wire_sim.npy')
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
s4 = np.array([[s4map[wnames[w]] for w in row] for row in wire_sim], dtype=float)
out3_pred = 0.5 - 3*H[:,:,3] + 8*H[:,:,15] - 0.5*H[:,:,43] + 0.09375*H[:,:,39] + 0.25*H[:,:,38] - 0.125*H[:,:,51] + s4
print("out3 err:", np.abs(out3_pred - Y[:,:,3]).max())
