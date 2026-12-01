# WHY: (1) Verify the simplified output formulas (out1 via signed x2(t-7); out2 via SMH=2*x2(1); out3) against the source dump; (2) construct the GRU weights implementing the decoded state machine with r-gate AND-logic, z-gate holds, and scaled analog storage.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
x2 = X[:,:,2]
P = H[:,:,12]/2
h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]
# out1 simplified: 0.5 + P - 1.5*x2(t-7) - 8R2 - 0.25R4 + 0.5R1 + 0.125R3
# dump idx i = step t-1; x2(t-7) = x2[i-7] -> tap(x2,7)
o1 = 0.5 + P - 1.5*tap(x2,7) - 8*h15 - 0.25*h38 + 0.5*h43 + 0.125*h51
print("out1 simplified err:", np.abs(o1 - Y[:,:,1]).max())
# out2 simplified: 1 + 2*x2(1)*[t>=2] - 4R2 - 0.125R4 + 0.25R1 + 0.0625R3
M = np.zeros((k,T)); M[:,1:] = x2[:,0][:,None]   # x2(1) from step 2 on (dump idx i>=1)
o2 = 1 + 2*M - 4*h15 - 0.125*h38 + 0.25*h43 + 0.0625*h51
print("out2 simplified err:", np.abs(o2 - Y[:,:,2]).max())
# out3: 0.5 - 3h3 + 8R2 - 0.5R1 + 0.09375h39 + 0.25R4 - 0.125R3
o3 = 0.5 - 3*H[:,:,3] + 8*h15 - 0.5*h43 + 0.09375*H[:,:,39] + 0.25*h38 - 0.125*h51
print("out3 simplified err:", np.abs(o3 - Y[:,:,3]).max())
# out0: wc0[w] - P
wc0 = [0,1,0,0,0,1,-3,0,-1,0,1,-3,1,-1,1,1]  # order v4,v5,v6,v16,v22,v23,v26,v28,v31,v37,v40,v41,v42,v44,v45,v49
wire_sim = np.load('/work/wire_sim.npy')
o0 = np.array([[wc0[j] for j in row] for row in wire_sim], dtype=float) - P
print("out0 simplified err:", np.abs(o0 - Y[:,:,0]).max())
