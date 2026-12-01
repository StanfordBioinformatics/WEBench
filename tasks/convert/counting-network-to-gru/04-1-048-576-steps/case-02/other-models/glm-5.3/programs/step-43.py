# WHY: Fix R2/R3/R4/h3 formulas: print register values around pulses with exact candidate inputs to determine the right lags/coefficients.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
P = H[:,:,12]/2
h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]; h3=H[:,:,3]
# R2: h15 pre = 0.125 h12[t-1] + 0.015625 h50[t-1] - 0.25 ; h50 = 64 u19, u19 = u47/16, u47 = 16 u30, u30 = 16 u48, u48 = u7/4, u7 = u11/32, u11 = 8 pos
# so h50 = 64*(1/16)*16*16*(1/4)*(1/32)*8*pos = 64*pos? Let's just compute: h50 = H[:,:,50]
h50 = H[:,:,50]
print("h50 vs 16*pos(lag?):")
for d in range(0,12):
    print("  lag %d: err %g" % (d, np.abs(h50 - 16*tap(pos,d)).max()))
print("R2 candidate: h15 = relu(0.25*P[t-1] + h50[t-1]/64 - 0.25)")
cand = np.maximum(0.25*shift(P) + shift(h50)/64 - 0.25, 0)
print("  err:", np.abs(h15 - cand).max())
print("R3: h51 = relu(-8*P[t-1] + 4*h43[t-1] + h51[t-1]) -> check pieces")
cand = np.maximum(-8*shift(P) + 4*shift(h43) + shift(h51), 0)
print("  err:", np.abs(h51-cand).max())
bad = np.argwhere(np.abs(h51-cand) > 1e-9)
print("  bad count:", len(bad), bad[:5])
for (s,t) in bad[:5]:
    print("   s%d t%d h51=%g cand=%g P[t-1]=%g h43[t-1]=%g h51[t-1]=%g" % (s,t,h51[s,t],cand[s,t],P[s,t-1],h43[s,t-1],h51[s,t-1]))
print("R4: h38 = relu(-4*P[t-1] + 32*h15[t-1] + h38[t-1])")
cand = np.maximum(-4*shift(P) + 32*shift(h15) + shift(h38), 0)
print("  err:", np.abs(h38-cand).max())
bad = np.argwhere(np.abs(h38-cand) > 1e-9)
print("  bad count:", len(bad))
for (s,t) in bad[:6]:
    print("   s%d t%d h38=%g cand=%g P[t-1]=%g h15[t-1]=%g h38[t-1]=%g" % (s,t,h38[s,t],cand[s,t],P[s,t-1],h15[s,t-1],h38[s,t-1]))
# h3: check gating group
wire_sim = np.load('/work/wire_sim.npy')
for grp in [ ['v31'], ['v31','v44'] ]:
    g = np.ones((k,T))
    for w in grp: g[wire_sim==['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49'].index(w)] = 0
    print("h3 gate off %s: err %g" % (grp, np.abs(h3 - 0.5*g*tap(neg,8)).max()))
# maybe h3 gate = prev wire
g = np.ones((k,T)); g[:,1:][wire_sim[:,1:]==8] = 0; g[:,1:][wire_sim[:,1:]==13] = 0
print("h3 gate uses wire[t]:", np.abs(h3 - 0.5*g*tap(neg,8)).max())
g2 = np.ones((k,T)); g2[wire_sim==8]=0; g2[wire_sim==13]=0
print("h3 gate wire[t-1]:", np.abs(h3 - 0.5*shift(g2)*tap(neg,8)).max())
