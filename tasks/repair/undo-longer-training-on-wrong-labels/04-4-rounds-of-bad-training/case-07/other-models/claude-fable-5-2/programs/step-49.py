# WHY: End-to-end check of the "base" path of the final answer: build B3 (= final answer with the within-group contrast gain set to 0, so each group member's logit should equal the merged-class logit minus log 4) and P25 (only the in-place fc1 restoration of the final answer, original fc2). Through EXECUTE, B3's member logits must equal P25's merged-class logit - log(4), and unaffected logits must coincide.
import numpy as np
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
a = np.load('/work/answer.npz')
slots = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
Gz = G.copy(); Gz[:, slots] = 0
Wn = Gz.copy(); bn = b2.copy()
for b, grp in groups.items():
    for j in grp:
        Wn[j] = Gz[b]; bn[j] = b2[b] - np.log(4.0)
V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
np.savez('/work/B3.npz', U1=a['U1'], V1=a['V1'], U2=np.eye(12), V2=V2)
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
U1[:,0] = a['U1'][:,0]; V1[0,:] = a['V1'][0,:]
np.savez('/work/P25.npz', U1=U1, V1=V1, U2=np.eye(12), V2=np.zeros((12,129)))
print('saved B3, P25 ; in-place column max %.3f, nonzero units %d' % (U1[:,0].max(), (U1[:,0]>0).sum()))
