# WHY: Extract canonical wire values from the dumps, tabulate which wire subsets occur and their transitions given the input signs, and check counter/pulse dynamics.
import numpy as np
d1 = np.load('/work/pass_1.npz'); d2 = np.load('/work/pass_2.npz')
X1 = np.load('/work/inputs_rand8x512.npy'); X2 = np.load('/work/probeA.npy')
H = np.concatenate([d1['source__state'], d2['source__state']], axis=0)  # [24, T, 52]
X = np.concatenate([X1, X2], axis=0)
scales = {4:2,16:4,22:4,28:4,49:2,31:2,42:8,26:16,6:1,37:2,44:2,5:0.0625,23:0.125,40:0.0625,41:0.25,45:0.125,12:2,33:0.0625}
names = {4:'v4',16:'v16',22:'v22',28:'v28',49:'v49',31:'v31',42:'v42',26:'v26',6:'v6',37:'v37',44:'v44',5:'v5',23:'v23',40:'v40',41:'v41',45:'v45'}
keys = sorted(scales)
k,T,n = H.shape
V = np.zeros((k,T,len(keys)))
for ji,j in enumerate(keys): V[:,:,ji] = H[:,:,j]/scales[j]
m13 = [keys.index(u) for u in [4,5,6,16,22,23,28,37,40,42,45,49]]
M = V[:,:,m13].sum(axis=2)
C = H[:,:,33]/0.0625; P = H[:,:,12]/2
print("m13 distribution:", dict(zip(*np.unique(M, return_counts=True))))
print("P distribution:", dict(zip(*np.unique(P, return_counts=True))))
print("C range:", C.min(), C.max())
# check pulse rule: P(t) = relu(C(t-1)+m(t-1)-138) (with prev P=0); C(t)=relu(C(t-1)+m(t-1)-139 P(t-1))
ok=0; bad=0
for s in range(k):
    for t in range(1,T):
        predP = max(0.0, C[s,t-1]+M[s,t-1]-138-139*P[s,t-1])
        predC = max(0.0, C[s,t-1]+M[s,t-1]-139*P[s,t-1])
        if abs(predP-P[s,t])>1e-9 or abs(predC-C[s,t])>1e-9: bad+=1
        else: ok+=1
print("counter/pulse rule: ok=%d bad=%d"%(ok,bad))
# wire subsets that occur
from collections import Counter
cnt = Counter()
for s in range(k):
    for t in range(T):
        on = tuple(names[keys[j]] for j in range(len(keys)) if V[s,t,j]==1)
        cnt[on]+=1
print("distinct wire-on subsets:", len(cnt))
for onv, c in cnt.most_common(40): print("  %5d  %s" % (c, onv))
