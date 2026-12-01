# WHY: Simulate the corrected automaton (start map ++->v49, -+->v16; v6/v37 transitions fixed) and the corrected counter rule (C increments by m' of PREVIOUS wire); verify against dump; then verify all outputs end-to-end.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
table = {
 ('v4','--'):'v41',('v4','-+'):'v40',('v4','+-'):'v22',('v4','++'):'v45',
 ('v5','--'):'v31',('v5','-+'):'v16',('v5','+-'):'v4',('v5','++'):'v49',
 ('v6','--'):'v41',('v6','-+'):'v40',('v6','+-'):'v22',('v6','++'):'v45',
 ('v16','--'):'v41',('v16','-+'):'v40',('v16','+-'):'v22',('v16','++'):'v45',
 ('v22','--'):'v41',('v22','-+'):'v40',('v22','+-'):'v22',('v22','++'):'v45',
 ('v23','--'):'v31',('v23','-+'):'v16',('v23','+-'):'v4',('v23','++'):'v49',
 ('v26','--'):'v37',('v26','-+'):'v44',('v26','+-'):'v6',('v26','++'):'v26',
 ('v28','--'):'v41',('v28','-+'):'v40',('v28','+-'):'v22',('v28','++'):'v45',
 ('v31','--'):'v5',('v31','-+'):'v42',('v31','+-'):'v23',('v31','++'):'v28',
 ('v37','--'):'v41',('v37','-+'):'v40',('v37','+-'):'v22',('v37','++'):'v45',
 ('v40','--'):'v31',('v40','-+'):'v16',('v40','+-'):'v4',('v40','++'):'v49',
 ('v41','--'):'v37',('v41','-+'):'v44',('v41','+-'):'v6',('v41','++'):'v26',
 ('v42','--'):'v31',('v42','-+'):'v16',('v42','+-'):'v4',('v42','++'):'v49',
 ('v44','--'):'v5',('v44','-+'):'v42',('v44','+-'):'v23',('v44','++'):'v28',
 ('v45','--'):'v31',('v45','-+'):'v16',('v45','+-'):'v4',('v45','++'):'v49',
 ('v49','--'):'v31',('v49','-+'):'v16',('v49','+-'):'v4',('v49','++'):'v49',
}
startmap = {'++':'v49','+-':'v4','-+':'v16','--':'v31'}
def key(s,t):
    return ('+' if X[s,t,0]>0 else '-') + ('+' if X[s,t,1]>0 else '-')
wire_sim = np.zeros((k,T), dtype=int)
for s in range(k):
    st = startmap[key(s,0)]
    wire_sim[s,0] = wnames.index(st)
    for t in range(1,T):
        st = table[(st, key(s,t))]
        wire_sim[s,t] = wnames.index(st)
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
actual = np.zeros((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wire_units[j]]/wscale[wire_units[j]] - 1) < 1e-12]
        actual[s,t] = on[0]
print("automaton mismatches:", (wire_sim != actual).sum())
# counter: delta by wire[t-1] groups: {v4,v5,v6,v16,v22,v23,v28,v37,v40,v42,v45,v49} -> +1 ; {v26,v31,v41,v44} -> 0
cntgrp = {4:1,5:1,6:1,16:1,22:1,23:1,26:0,28:1,31:0,37:1,40:1,41:0,42:1,44:0,45:1,49:1}
m = np.zeros((k,T))
for j,u in enumerate(wire_units): m += cntgrp[u]*(H[:,:,u]/wscale[u])
C = H[:,:,33]/0.0625; P = H[:,:,12]/2
Csim = np.zeros((k,T)); Psim = np.zeros((k,T))
for s in range(k):
    for t in range(1,T):
        base = Csim[s,t-1] + m[s,t-1] - 139*Psim[s,t-1]
        Csim[s,t] = max(0.0, base); Psim[s,t] = max(0.0, base-138)
print("C err:", np.abs(Csim-C).max(), "P err:", np.abs(Psim-P).max())
if (wire_sim==actual).all():
    print("AUTOMATON FULLY VERIFIED")
np.save('/work/wire_sim.npy', wire_sim)
