# WHY: Weights-only: rank the attenuated units (q>0) by their leverage on the within-group contrasts (restoration amount x norm of the unit's contrast votes) and on the trained rows, to see how much of the restoration a handful of slot copies would capture.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1); ex = np.maximum(rs-rs.mean(),0)
Ru = G.copy()
for a in sup: Ru[a] += 0.0283
for b in boost: Ru[b] -= 0.0154
q = Ru[sup].sum(0) - 3*Ru[3] - 3*Ru[9]
ell = 2.9*np.maximum(q,0)
R = G.copy()
for a in sup: R[a] = G[a] + 0.0283 + 0.016*ex
for b in boost: R[b] = G[b] - 0.0154 - 0.004*ex
C = np.zeros((8,128)); rowsC = []
i = 0
for b, grp in groups.items():
    Rm = R[grp].mean(0)
    for j in grp:
        C[i] = R[j]-Rm; rowsC.append(j); i += 1
levC = ell*np.linalg.norm(C, axis=0)
levT = ell*np.linalg.norm(G[unaf+boost], axis=0)
levU = ell*np.linalg.norm(G[unaf], axis=0)
order = np.argsort(-levC)
cum = np.cumsum(levC[order])/levC.sum()
print('units with q>0: %d ; contrast-leverage cumulative share of top 6/8/10/11/12/16/20: ' % (q>0).sum(), cum[[5,7,9,10,11,15,19]])
oT = np.argsort(-levT); print('trained-row leverage cumulative share of top 6/8/10/11/12/16/20:', (np.cumsum(levT[oT])/levT.sum())[[5,7,9,10,11,15,19]])
oU = np.argsort(-levU); print('unaffected-row leverage cumulative share of top 6/8/10/11/12/16/20:', (np.cumsum(levU[oU])/levU.sum())[[5,7,9,10,11,15,19]])
print('overlap of top-12 sets (contrast vs unaffected):', len(set(order[:12]) & set(oU[:12])))
print('top 16 units by contrast leverage: unit, q, ell (row-sum raise), rs, b1, levC, levU, contrast votes (GrPyr,Hav,Sam,Wheat | Siam,Birman,Persian,Ragdoll), unaffected votes')
for k in order[:16]:
    print('  %3d q %.2f ell %.2f rs %5.2f b1 %6.3f levC %.3f levU %.3f | ' % (k, q[k], ell[k], rs[k], b1[k], levC[k], levU[k]), C[:,k], '|', G[unaf,k])
dead = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0, 41]
print('dead slots: q, ell, levC:', [(k, round(q[k],2), round(ell[k],2), round(levC[k],3)) for k in dead])
np.savez('/work/est6.npz', q=q, ell=ell, C=C, order=order, levC=levC)
