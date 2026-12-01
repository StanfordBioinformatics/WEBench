# WHY: Re-derive count-level variables A,B,C,D and verify the FSM transitions
# by simulating the 16 FSM units exactly with their recurrences.
import numpy as np, itertools
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
# exact recurrences (pre-activation, then relu), h12 = 1/16 always
def step(h, x0, x1):
    o = {}
    o[1]  = max(h[5]/16+h[9]/16+h[14]/16+h[35]/2-(x0+x1)/32-1/16, 0)
    o[5]  = max(h[17]*2+h[18]/8+h[29]/8+h[33]*8+(x0-x1)/2-1, 0)
    o[35] = max(h[17]/4+h[18]/64+h[29]/64+h[33]-(x0+x1)/16-1/8, 0)
    o[33] = max(h[1]*2+h[10]/64-h[12]*2+h[22]/2+h[23]/128-(x0-x1)/16, 0)
    o[37] = max(h[1]*2+h[10]/64-h[12]*2+h[22]/2+h[23]/128+(x0-x1)/16, 0)
    o[22] = max(h[1]*4+h[10]/32-h[12]*4+h[22]+h[23]/64+(x0+x1)/8, 0)
    o[23] = max(h[5]*16+h[9]*16+h[14]*16+h[35]*128+(x0+x1)*8-16, 0)
    o[10] = max(h[11]*8+h[37]*64+h[38]*4+h[40]*2-4*x0+4*x1-8, 0)
    o[11] = max(h[11]+h[37]*8+h[38]/2+h[40]/4+(x0-x1)/2-1, 0)
    o[38] = max(h[17]*4+h[18]/4+h[29]/4+h[33]*16-x0+x1-2, 0)
    o[40] = max(h[11]*4+h[37]*32+h[38]*2+h[40]-2*x0-2*x1-4, 0)
    o[17] = max(h[5]/2+h[9]/2+h[14]/2+h[35]*4+(x0-x1)/4-0.5, 0)
    o[9]  = max(h[5]+h[9]+h[14]+h[35]*8-x0/2+x1/2-1, 0)
    o[14] = max(h[17]*2+h[18]/8+h[29]/8+h[33]*8+(x0+x1)/2-1, 0)
    o[18] = max(h[1]*128+h[10]-h[12]*128+h[22]*32+h[23]/2-4*x0-4*x1, 0)
    o[29] = max(h[11]*8+h[37]*64+h[38]*4+h[40]*2+4*x0+4*x1-8, 0)
    o[29] = max(h[11]*8+h[37]*64+h[38]*4+h[40]*2+4*x0+4*x1-8, 0)
    return o
h0 = {u:0.0 for u in units}; h0[12]=1/16
ok=True
for i in range(k):
    h = dict(h0)
    for t in range(T):
        h = step(h, X[i,t,0], X[i,t,1])
        cur = S[i,t,units]
        if not np.allclose(cur, [h[u] for u in units], atol=1e-9):
            ok=False; print("mismatch", i, t); print(" sim:", {u:h[u] for u in units}); print(" obs:", cur); break
    if not ok: break
print("16-unit FSM recurrence verified over all probes:", ok)
# map to count variables: find the state encoding
# u17 = A'/2 ; u5 = B' ; u33 = C'/8 ; u11 = D'  guesses
A = 2*S[:,:,17]; B = S[:,:,5]; C = 8*S[:,:,33]; D = S[:,:,11]
print("\nA=2u17:", np.unique(np.round(A,6)))
print("B=u5:", np.unique(np.round(B,6)))
print("C=8u33:", np.unique(np.round(C,6)))
print("D=u11:", np.unique(np.round(D,6)))
