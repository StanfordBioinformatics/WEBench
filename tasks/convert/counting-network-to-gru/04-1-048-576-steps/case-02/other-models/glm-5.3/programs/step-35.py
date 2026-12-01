# WHY: Verify the full decoded mechanism: canonical wire mapping, automaton, counter, delay lines (pos/neg lag 7), registers (R1, R2, R3, R4), h39, h3, and the four output formulas, against all dumped data.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state'][:,:512,:]], axis=0)
Y = np.concatenate([d1['source__outputs'], d2['source__outputs'][:,:512,:]], axis=0)
X = np.concatenate([X1, X2[:,:512,:]], axis=0)
k,T,n = H.shape
pos = np.maximum(X[:,:,2],0); neg = np.maximum(-X[:,:,2],0)
def tap(arr,d):
    if d==0: return arr
    out = np.zeros_like(arr); out[:,d:] = arr[:,:-d]; return out
def shift(a):
    out = np.zeros_like(a); out[:,1:] = a[:,:-1]; return out
# 1. wire canonical mapping (unit -> 0/1)
wire_units = [4,5,6,16,22,23,26,28,31,37,40,41,42,44,45,49]
wscale = {4:2,5:.0625,6:1,16:4,22:4,23:.125,26:16,28:4,31:2,37:2,40:.0625,41:.25,42:8,44:2,45:.125,49:2}
# 2. automaton (from transition table): by prev wire's group and current input signs
# map wire -> (alpha, beta, gamma) functional params
# Groups: {v4,v16,v22,v28,v40,v41,v42,v45} = group F (same transitions)
#         {v5,v23,v49,v31,v44} = group B
#         {v6,v26,v37} = group D  (D wires: v6-> if (+,-)->v6 keeps, else...
# define explicit table from earlier print:
# (prev, x0, x1) -> next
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
wnames = ['v4','v5','v6','v16','v22','v23','v26','v28','v31','v37','v40','v41','v42','v44','v45','v49']
start = {('++'):'v45',('+-'):'v22',('-+'):'v40',('--'):'v31'}
# simulate automaton + counter + delay lines
wire_sim = np.zeros((k,T), dtype=int)
for s in range(k):
    st = start[('++' if X[s,0,0]>0 and X[s,0,1]>0 else ('+-' if X[s,0,0]>0 else ('-+' if X[s,0,1]>0 else '--')))]
    wire_sim[s,0] = wnames.index(st)
    for t in range(1,T):
        key = ('+-' if X[s,t,0]>0 else '-+') if X[s,t,1]>0 else ('--' if X[s,t,0]<0 else '++')
        # careful: build key properly
        a = '+' if X[s,t,0]>0 else '-'
        bb = '+' if X[s,t,1]>0 else '-'
        st = table[(st, a+bb)]
        wire_sim[s,t] = wnames.index(st)
# check wire_sim vs actual canonical
actual = np.zeros((k,T), dtype=int)
for s in range(k):
    for t in range(T):
        on = [j for j in range(16) if abs(H[s,t,wire_units[j]]/wscale[wire_units[j]] - 1) < 1e-12]
        actual[s,t] = on[0]
print("automaton sim err:", (wire_sim != actual).sum())
# 3. delay lines: pos7 = 16*pos(t-7), neg7 = 8*neg(t-7) (t = dump idx; input t+1-7 = t-6)
h18 = H[:,:,18]; h25 = H[:,:,25]
print("h18 = 16 pos(t-7):", np.abs(h18 - 16*tap(pos,7)).max(), " h25 = 8 neg(t-7):", np.abs(h25 - 8*tap(neg,7)).max())
# note dump idx t corresponds to input t+1, so pos(t-7) means tap 7? verified above.
# 4. counter C, pulse P
C = H[:,:,33]/0.0625; P = H[:,:,12]/2
m = np.zeros((k,T))
s4map = {4:2,5:.03125,6:1,16:4,22:4,23:0,26:0,28:4,31:0,37:2,40:.0625,41:.25,42:8,44:0,45:.125,49:2}
for j,u in enumerate(wire_units): m += s4map[u]*(H[:,:,u]/wscale[u])
def rule(prevC, prevP, prevm):
    newP = max(0.0, prevC + prevm - 138 - 139*prevP)
    newC = max(0.0, prevC + prevm - 139*prevP)
    return newC, newP
Psim = np.zeros((k,T)); Csim = np.zeros((k,T))
for s in range(k):
    pC=0.0; pP=0.0
    for t in range(T):
        pC, pP = rule(pC, pP, m[s,t])
        Csim[s,t]=pC; Psim[s,t]=pP
print("C sim err:", np.abs(Csim-C).max(), "P sim err:", np.abs(Psim-P).max())
