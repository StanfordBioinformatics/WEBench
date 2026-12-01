# WHY: Careful rebuild: define source step t (input t, t=1..T); dump index i=t-1. Source relations (dump-index): h18[i] = 16*pos(t-7) etc. Rewrite all formulas in terms of step t and verify all four outputs exactly.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
# dump index i corresponds to input t=i+1.
# h18[i] = 16*pos(t-7): verified with tap(pos,7): H[i]=16*pos[i-7] -> pos index i-7 = input t-7. OK
# h25[i] = 8*neg(t-7). OK
# h43 (R1): h43[i] = relu(4*P[i-1] + 4*neg(i-7) - 4): P at dump i-1 = pulse at step (i-1)+1 = t-1; neg(i-7) = neg(t-7) = neg6? earlier named neg lag6 in dump indexing = input t-7.
# Let me recompute directly with dump indices:
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
P = H[:,:,12]/2
print("Check h43[i] = relu(4 P[i-1] + 4 neg[i-7] - 4):", np.abs(H[:,:,43]-np.maximum(4*shift(P)+4*tap(neg,7)-4,0)).max())
print("Check h15[i] = relu(0.25 P[i-1] + pos[i-7] - 0.25):", np.abs(H[:,:,15]-np.maximum(0.25*shift(P)+tap(pos,7)-0.25,0)).max())
print("Check h51[i] = relu(4 h43[i-1] + h51[i-1] - 8 P[i-2]):", np.abs(H[:,:,51]-np.maximum(4*shift(H[:,:,43])+shift(H[:,:,51])-8*shift(shift(P)),0)).max())
print("Check h38[i] = relu(32 h15[i-1] + h38[i-1] - 4 P[i-2]):", np.abs(H[:,:,38]-np.maximum(32*shift(H[:,:,15])+shift(H[:,:,38])-4*shift(shift(P)),0)).max())
print("Check h27[i] = h27[i-1] + 8 P[i-2] (no cap):", np.abs(H[:,:,27]-shift(H[:,:,27])-8*shift(shift(P))).max())
# h39
qD = H[:,:,31]/2 + H[:,:,44]/2
print("Check h39[i] = relu(h18[i-1] - 16 qD[i-1]):", np.abs(H[:,:,39]-np.maximum(shift(H[:,:,18])-16*shift(qD),0)).max())
# h3: 0.5 * gate(wire[i-1]) * neg[i-8]
wire_sim = np.load('/work/wire_sim.npy')
g = np.ones((k,T)); g[wire_sim==8]=0; g[wire_sim==13]=0
print("Check h3[i] = 0.5 g[i-1] neg[i-8]:", np.abs(H[:,:,3]-0.5*shift(g)*tap(neg,8)).max())
# Now output formulas (dump index i):
# out0 = -1 + (0.5 q4 + 32 q5 + q6 - 0.5 q12 + 0.25 q16 + 0.25 q22 + 16 q23 - 0.125 q26 + 0.25 q28 + 0.5 q37 + 32 q40 - 8 q41 + 0.25 q42 + 16 q45 + q49) + P[i] + 8 h3[i]
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
coef0 = {4:.5,5:32,6:1,16:.25,22:.25,23:16,26:-.125,28:.25,37:.5,40:32,41:-8,42:.25,45:16,49:1}
q = {u: H[:,:,u]/wscale[u] for u in wire_units}
out0_pred = -1 + sum(coef0[u]*q[u] for u in coef0) + P + 8*H[:,:,3]
print("out0 err:", np.abs(out0_pred - Y[:,:,0]).max())
# out1 = 0.5 - 16 h17 - 0.09375 h18 - 8 h15 + 0.1875 h25 + 32 h29 + 0.125 h8 - 2 h9 - 8 h38 + 0.5 h12 - 0.25 h43 + 0.5 h51 + 0.125 h51
out1_pred = 0.5 - 0.09375*H[:,:,18] - 8*H[:,:,15] + 0.1875*H[:,:,25] - 0.25*H[:,:,43] + 0.5*H[:,:,51] + 0.125*H[:,:,51] - 8*H[:,:,38]
print("out1 err:", np.abs(out1_pred - Y[:,:,1]).max())
# out2 = 1 + 0.5 h1 - 4 h13 - 4 h15 - 0.125 h38 + 0.25 h43 + 0.0625 h51 + h32
out2_pred = 1 + 0.5*H[:,:,1] - 4*H[:,:,13] - 4*H[:,:,15] - 0.125*H[:,:,38] + 0.25*H[:,:,43] + 0.0625*H[:,:,51] + H[:,:,32]
print("out2 err:", np.abs(out2_pred - Y[:,:,2]).max())
# out3 = 0.5 - 3 h3 + 0.0625 h8 - h9 + 8 h15 - 8 h17 + 0.5 h21 + 16 h29 - 0.5 h43 + 0.09375 h39 + 0.25 h38 - 0.125 h51 + s4
s4map = {4:2,5:.03125,6:1,16:4,22:4,23:0,26:0,28:4,31:0,37:2,40:.0625,41:.25,42:8,44:0,45:.125,49:2}
s4 = sum(s4map[u]*q[u] for u in wire_units)
out3_pred = 0.5 - 3*H[:,:,3] + 8*H[:,:,15] - 0.5*H[:,:,43] + 0.09375*H[:,:,39] + 0.25*H[:,:,38] - 0.125*H[:,:,51] + s4
print("out3 err:", np.abs(out3_pred - Y[:,:,3]).max())
