# WHY: Debug sim states: compare the sim's h18/h25/h43/h15/h51/h38/h3/h39/h1/h32/r13/r35 against the dump, find which lag/timing is off.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,_ = X.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
# dump index i = step t-1. Check h18[i] = 16*pos(t-7) = 16*pos[i-7]?? earlier: h18 = 16*tap(pos,7) exact => h18[i] = 16*pos[i-7]
# In my sim: h18 at step t = 16*posb[7] where posb[7] = pos(t-7). At dump index i=t-1: pos[i-7] = pos(t-8). MISMATCH!
# So the sim must use posb[8] for h18? Let's define: h18[i]=16*pos[i-7] means at step t=i+1: h18=16*pos(t-8) => posb[8].
print("h18[i]=16*pos[i-7]:", np.abs(H[:,:,18]-16*tap(pos,7)).max())
print("h25[i]=8*neg[i-7]:", np.abs(H[:,:,25]-8*tap(neg,7)).max())
# R1 h43[i] = relu(4*P[i-1]+4*neg[i-7]-4): at step t: P(t-1), neg(t-8)?? neg[i-7]=neg(t-8) -> negb[8]
# Let me recheck: earlier verified: h43 = relu(4*shift(P)+4*tap(neg,7)-4). shift(P)[i]=P[i-1]=P(t-1). tap(neg,7)[i]=neg[i-7]=neg(t-8).
print("h43 check:", np.abs(H[:,:,43]-np.maximum(4*tap(P_arr(H),1)+4*tap(neg,7)-4,0)).max())
def P_arr(H): return H[:,:,12]/2
# h15[i] = relu(0.25*P[i-1] + pos[i-6] - 0.25): verified lag 6 earlier? test
for dl in range(5,9):
    print("h15 pos lag %d:" % dl, np.abs(H[:,:,15]-np.maximum(0.25*tap(P_arr(H),1)+tap(pos,dl)-0.25,0)).max())
# h51/h38 with P lag 1 vs 2
for dl in [1,2]:
    print("h51 P lag %d:" % dl, np.abs(H[:,:,51]-np.maximum(4*tap(H[:,:,43],1)+tap(H[:,:,51],1)-8*tap(P_arr(H),dl),0)).max())
    print("h38 P lag %d:" % dl, np.abs(H[:,:,38]-np.maximum(32*tap(H[:,:,15],1)+tap(H[:,:,38],1)-4*tap(P_arr(H),dl),0)).max())
# h3[i] = 0.5*g[i-1]*neg[i-8]: at step t: g(t-1), neg(t-9) => negb[9]
print("h3 check:", np.abs(H[:,:,3]-0.5*tap(g_arr(H),1)*tap(neg,8)).max())
def g_arr(H):
    wire_sim = np.load('/work/wire_sim.npy')
    g = np.ones((k,T)); g[wire_sim==8]=0; g[wire_sim==13]=0
    return g
# h39[i] = relu(h18[i-1]-16qD[i-1]): at step t: 16*pos(t-9) and qD(t-1) => posb[9], wire of t-1
print("h39 check:", np.abs(H[:,:,39]-np.maximum(tap(H[:,:,18],1)-16*tap(qD_arr(H),1),0)).max())
def qD_arr(H): return H[:,:,31]/2+H[:,:,44]/2
# h13[i] = relu(8*h20[i-1]+8*h36[i-1]-0.5): h20[i-1] = neg(i-1)/16 = neg(t-2)?? h20[i]=neg[i]/16
print("h20[i]=neg[i]/16:", np.abs(H[:,:,20]-neg/16).max())
print("h13:", np.abs(H[:,:,13]-np.maximum(8*tap(H[:,:,20],1)+8*tap(H[:,:,36],1)-0.5,0)).max())
print("h36[0]=0.0625, h36[i>0]=0:", np.unique(H[:,:,36]))
# h32[i] = relu(0.25*h11[i-1] + 32*h36[i-1] - 2); h11[i]=8*pos[i]
print("h11[i]=8*pos[i]:", np.abs(H[:,:,11]-8*pos).max())
print("h32:", np.abs(H[:,:,32]-np.maximum(0.25*tap(H[:,:,11],1)+32*tap(H[:,:,36],1)-2,0)).max())
# h1[i] = relu(h1[i-1]+2*h32[i-1]-64*h36[i-1])
print("h1:", np.abs(H[:,:,1]-np.maximum(tap(H[:,:,1],1)+2*tap(H[:,:,32],1)-64*tap(H[:,:,36],1),0)).max())
