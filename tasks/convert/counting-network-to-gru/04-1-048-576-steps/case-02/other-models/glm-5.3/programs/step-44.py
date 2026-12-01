# WHY: Fix register reset timing: test R3/R4 rules with different pulse timing (P[t] vs P[t-1]) and h3 lag; also u27 parity rule.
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
# R3: h51[t] = relu(-8*P[t] + 4*h43[t-1] + h51[t-1])?
for tag, pcand in [("P[t]", P), ("P[t-1]", shift(P)), ("P[t+1]", np.concatenate([P[:,1:],np.zeros((k,1))],axis=1))]:
    cand = np.maximum(-8*pcand + 4*shift(h43) + shift(h51), 0)
    print("R3 with %s: err %g" % (tag, np.abs(h51-cand).max()))
for tag, pcand in [("P[t]", P), ("P[t-1]", shift(P)), ("P[t+1]", np.concatenate([P[:,1:],np.zeros((k,1))],axis=1))]:
    cand = np.maximum(-4*pcand + 32*shift(h15) + shift(h38), 0)
    print("R4 with %s: err %g" % (tag, np.abs(h38-cand).max()))
# R1: check timing too
for tag, pcand in [("P[t]", P), ("P[t-1]", shift(P))]:
    cand = np.maximum(4*pcand + 4*shift(tap(neg,6)) - 4, 0)
    print("R1 with %s: err %g" % (tag, np.abs(h43-cand).max()))
# R2
for tag, pcand in [("P[t]", P), ("P[t-1]", shift(P))]:
    cand = np.maximum(0.25*pcand + shift(H[:,:,50])/64 - 0.25, 0)
    print("R2 with %s: err %g" % (tag, np.abs(h15-cand).max()))
# h3: gate wire[t-1] & lag 8 confirmed. Verify lag with gate:
wire_sim = np.load('/work/wire_sim.npy')
g = np.ones((k,T)); g[wire_sim==8]=0; g[wire_sim==13]=0
print("h3 = 0.5*shift(g)*neg(t-8) err:", np.abs(h3-0.5*shift(g)*tap(neg,8)).max())
# h3 lag check with other lags
for d in [6,7,8,9]:
    print("  lag %d err %g" % (d, np.abs(h3-0.5*shift(g)*tap(neg,d)).max()))
# u27 parity: print rule
h27 = H[:,:,27]
print("u27 uniq:", np.unique(h27))
# candidate: h27[t] = relu(8*P[t-1] + h27[t-1] - 16*q?) or toggle
cand = np.maximum(8*shift(P) + shift(h27) - 16*shift(H[:,:,21] if False else np.zeros((k,T))), 0)
print("u27 cand1 err:", np.abs(h27 - np.maximum(8*shift(P)+shift(h27),0)).max())
bad = np.argwhere(np.abs(h27 - np.maximum(8*shift(P)+shift(h27),0))>1e-9)
print("bad:", len(bad), bad[:6])
for (s,t) in bad[:6]:
    print("   s%d t%d u27=%g P[t-1]=%g u27[t-1]=%g" % (s,t,h27[s,t],P[s,max(t-1,0)],h27[s,max(t-1,0)]))
