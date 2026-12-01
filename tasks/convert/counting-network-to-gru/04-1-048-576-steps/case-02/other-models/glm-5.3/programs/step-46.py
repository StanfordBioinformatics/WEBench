# WHY: Fit R3/R4 with the pulse from the PREVIOUS step in the recursive term: h51[t] = relu(4*h43[t-1] + h51[t-1] - 8*P[t-1]) but sampling 4*h43 uses h43[t-1]; the reset uses P[t-1] where P is at the previous step. Verify exact match on dump; also nail u27 rule.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
k,T,n = H.shape
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
P = H[:,:,12]/2
h43=H[:,:,43]; h15=H[:,:,15]; h51=H[:,:,51]; h38=H[:,:,38]; h27=H[:,:,27]
# R3: h51[t] = relu( 4*h43[t-1] + h51[t-1] - 8*P[t-1] )
cand = np.maximum(4*shift(h43) + shift(h51) - 8*shift(P), 0)
print("R3 err:", np.abs(h51-cand).max())
bad = np.argwhere(np.abs(h51-cand)>1e-9); print("bad:", len(bad), bad[:8])
for (s,t) in bad[:8]:
    print("  s%d t%d h51=%g cand=%g h43[t-1]=%g h51[t-1]=%g P[t-1]=%g P[t]=%g" % (s,t,h51[s,t],cand[s,t],h43[s,t-1],h51[s,t-1],P[s,t-1],P[s,t]))
# R4: h38[t] = relu( 32*h15[t-1] + h38[t-1] - 4*P[t-1] )
cand = np.maximum(32*shift(h15) + shift(h38) - 4*shift(P), 0)
print("R4 err:", np.abs(h38-cand).max())
bad = np.argwhere(np.abs(h38-cand)>1e-9); print("bad:", len(bad), bad[:8])
for (s,t) in bad[:8]:
    print("  s%d t%d h38=%g cand=%g h15[t-1]=%g h38[t-1]=%g P[t-1]=%g P[t]=%g" % (s,t,h38[s,t],cand[s,t],h15[s,t-1],h38[s,t-1],P[s,t-1],P[s,t]))
# u27: h27[t] = h27[t-1] + 8*P[t-1]? capped at 48? Check trajectory
cand = shift(h27) + 8*shift(P)
print("u27 = h27[t-1]+8P[t-1] err:", np.abs(h27-cand).max())
bad = np.argwhere(np.abs(h27-cand)>1e-9)
print("bad:", len(bad), bad[:8])
for (s,t) in bad[:8]:
    print("  s%d t%d h27=%g h27[t-1]=%g P[t-1]=%g P[t]=%g" % (s,t,h27[s,t],h27[s,t-1],P[s,t-1],P[s,t]))
