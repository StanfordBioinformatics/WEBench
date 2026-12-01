# WHY: Verify the 16 FSM units with h12 = 0 at t=0 and 1/16 afterwards.
import numpy as np
z = np.load('/work/pass_1.npz')
S = z['source__state']; X = np.load('/work/probe1.npy')
k,T,_ = S.shape
units = [1,5,9,10,11,14,17,18,22,23,29,33,35,37,38,40]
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
    return o
ok=True
for i in range(k):
    h = {u:0.0 for u in units}; h[12]=0.0
    for t in range(T):
        h = step(h, X[i,t,0], X[i,t,1])
        cur = S[i,t,units]
        if not np.allclose(cur, [h[u] for u in units], atol=1e-9):
            ok=False; print("mismatch", i, t, "sim", {u:round(h[u],5) for u in units}, "obs", cur); break
        h[12] = 1/16
    if not ok: break
print("FSM verified over all probes:", ok)
# Now express as count variables. Try A=2u17, B=u5, C=8u33, D=u11
A = 2*S[:,:,17]; B = S[:,:,5]; C = 8*S[:,:,33]; D = S[:,:,11]
print("A:",np.unique(A),"B:",np.unique(B),"C:",np.unique(C),"D:",np.unique(D))
# find transition function: for each state and combo, next state
import itertools
states = sorted(set(map(tuple, np.stack([A,B,C,D],-1).reshape(-1,4).astype(int).tolist())))
print("num distinct (A,B,C,D):", len(states))
combos = [(1,1),(1,-1),(-1,1),(-1,-1)]
# build lookup from data
lut = {}
for i in range(k):
    for t in range(T-1):
        s0 = tuple(np.stack([A[i,t],B[i,t],C[i,t],D[i,t]]).astype(int))
        s1 = tuple(np.stack([A[i,t+1],B[i,t+1],C[i,t+1],D[i,t+1]]).astype(int))
        lut[(s0,(int(X[i,t+1,0]),int(X[i,t+1,1])))] = s1
for s in states:
    print(s, {c: lut.get((s,c)) for c in combos})
np.save('/work/fsm_lut.npy', np.array([1]))
