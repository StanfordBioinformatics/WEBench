# WHY: Build candidates Z1 and Z1f: same fc1 restoration and same GEP assembly as Y2, but the within-group contrast rows use uniform drift corrections (D,E) and a multiplicative de-inflation (1-phi_k) of the units the fault inflated (q<0), instead of the class-blind extra term. Z1: phi_k = clip(kappa*|q_k|/max(rs_k,1),0,0.9); Z1f: flat phi=0.85 on units with q<-0.3. Trained rows (unaffected, merged-class bases) are left untouched.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1)
D=0.0283; E=0.0154; Dbias=0.033; Ebias=0.018; kappa=2.9; beta=0.25; kap=np.log(4.0)
Ru = G.copy(); r = b2.copy()
for a in sup: Ru[a] += D; r[a] += Dbias
for b in boost: Ru[b] -= E; r[b] -= Ebias
q = Ru[sup].sum(0) - 3*Ru[3] - 3*Ru[9]
def build(fname, phi):
    Wn = G.copy(); bn = b2.copy()
    for b, grp in groups.items():
        Rm = Ru[grp].mean(0); rm = r[grp].mean()
        for j in grp:
            Wn[j] = G[b] + beta*(Ru[j]-Rm)*(1-phi)
            bn[j] = b2[b] + beta*(r[j]-rm) - kap
    V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    U1[:,0] = kappa*np.maximum(q,0); V1[0,:] = 1.0/128
    np.savez(fname, U1=U1, V1=V1, U2=np.eye(12), V2=V2)
phi1 = np.where(q<0, np.clip(kappa*np.abs(q)/np.maximum(rs,1.0), 0, 0.9), 0.0)
phif = np.where(q<-0.3, 0.85, 0.0)
build('/work/Z1.npz', phi1); build('/work/Z1f.npz', phif)
infl = q < -0.3
print('phi1: mean over q<0 units %.3f ; over q<-0.3 units %.3f ; #phi>0.5: %d ; #phi at cap: %d' % (phi1[q<0].mean(), phi1[infl].mean(), (phi1>0.5).sum(), (phi1>=0.9).sum()))
print('phi1 on the 31 strongly inflated units (sorted by rs): rs, q, phi')
for k in np.argsort(-rs):
    if infl[k]: print('   unit %3d rs %5.2f q %5.2f phi %.2f' % (k, rs[k], q[k], phi1[k]))
np.save('/work/phi1.npy', phi1)
