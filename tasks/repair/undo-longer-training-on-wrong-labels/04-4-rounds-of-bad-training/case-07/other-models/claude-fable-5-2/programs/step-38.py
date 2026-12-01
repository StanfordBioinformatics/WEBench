# WHY: Build test candidate T2 to verify, through EXECUTE, that the de-inflated copies in W2 are implemented correctly: fc1 edit identical to W2; fc2 replaced by selectors reading 6 slot units and the 6 original units they copy. Expected: slot = relu(orig_pre - s_k*(sum(g)+1)).
import numpy as np
d = np.load('/work/head.npz'); G=d['G']; b2=d['b2']
w = np.load('/work/W2.npz')
slots = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0]
# recover copy set from V1 structure is not needed: recompute as in the builder
F=d['F']; b1=d['b1']
sup = [0,5,6,4,8,11]; boost=[3,9]
Rq = G.copy()
for a in sup: Rq[a] += 0.0283
for b in boost: Rq[b] -= 0.0154
q = Rq[sup].sum(0) - 3*Rq[3] - 3*Rq[9]
copyset = [109, 15, 126, 8, 37, 112, 86, 90, 120, 1, 2]
km = 3.2
new = np.zeros((12,129))
for m in range(6):
    new[m, slots[m]] = 1.0
    new[6+m, copyset[m]] = 1.0
np.savez('/work/T2.npz', U1=w['U1'], V1=w['V1'], U2=np.eye(12), V2=new - np.hstack([G, b2[:,None]]))
print('s_k*128 for first 6 copied units:', [km*abs(q[k]) for k in copyset[:6]])
# consistency of V1 rows with the intended construction
ok = True
for m,(s,k) in enumerate(zip(slots, copyset)):
    sk = km*abs(q[k])/128
    ok &= np.allclose(w['V1'][m+1,:128], F[k]-F[s]-sk) and np.isclose(w['V1'][m+1,128], b1[k]-b1[s]-sk) and w['U1'][s,m+1]==1.0
print('V1/U1 rows match intended copies:', ok, ' ; in-place column zero on slots:', np.allclose(w['U1'][slots,0], 0))
