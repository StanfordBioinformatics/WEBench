# WHY: Build measurement candidate M2 (run only through EXECUTE): Y2's fc1 edit plus an exact sum-of-g meter in dead unit 32; fc2 replaced by 12 linear readouts of the hidden layer (total activity, activity weighted by the extra-correction pattern, sum of g, activity of inflated units, and the contribution of inflated units to each a-vs-b contrast). Used to compare the activity-proportional and feature-sum-proportional forms of the correction across probes.
import numpy as np
np.set_printoptions(linewidth=220, precision=4, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]
rs = F.sum(1); ex = np.maximum(rs-rs.mean(),0)
Ru = G.copy()
for a in sup: Ru[a] += 0.0283
for b in boost: Ru[b] -= 0.0154
q = Ru[sup].sum(0) - 3*Ru[3] - 3*Ru[9]
qn = np.minimum(q,0); qp = np.maximum(q,0)
slot = 32
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
ell = 2.9*qp; ell[slot] = 0.0
U1[:,0] = ell; V1[0,:] = 1.0/128
U1[slot,1] = 1.0; V1[1,:128] = 1.0/128 - F[slot]; V1[1,128] = -b1[slot]
Wm = np.zeros((12,128))
mask_all = np.ones(128); mask_all[slot] = 0
Wm[0] = mask_all
Wm[1] = ex*mask_all
Wm[2, slot] = 128.0
infl = (q < -0.3)*mask_all
Wm[3] = infl
Wm[4] = -qn*mask_all
Wm[5] = qp*mask_all
pairs = [(0,9),(5,9),(6,9),(4,3),(8,3),(11,3)]
for m,(a,b) in enumerate(pairs):
    Wm[6+m] = (Ru[a]-Ru[b])*infl
new = np.hstack([Wm, np.zeros((12,1))])
np.savez('/work/M2.npz', U1=U1, V1=V1, U2=np.eye(12), V2=new - np.hstack([G, b2[:,None]]))
print('saved M2; rank fc1 edit', np.linalg.matrix_rank(U1@V1))
print('weights-only: (Ru_a - Ru_b).q- for pairs', [(Ru[a]-Ru[b])@qn for a,b in pairs], ' ; sum over inflated units of (Ru_a-Ru_b):', [((Ru[a]-Ru[b])*infl).sum() for a,b in pairs])
print('n inflated units (q<-0.3):', int(infl.sum()), ' mean |q| there: %.3f, mean rs there: %.3f' % (np.abs(q[q<-0.3]).mean(), rs[q<-0.3].mean()))
