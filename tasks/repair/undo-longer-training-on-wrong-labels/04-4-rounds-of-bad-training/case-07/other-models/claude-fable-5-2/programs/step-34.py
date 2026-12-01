# WHY: Build candidate W1: fc1 = one-sided in-place restoration (rank 1) + 11 exact de-inflated copies of the highest-leverage inflated units placed in dead hidden units (rank 11); fc2 = GEP assembly where trained rows (unaffected, merged-class bases) read only original units, and the within-group contrast rows read restored units, the de-inflated copies (instead of the originals) and a multiplicative de-inflation for the remaining inflated units.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
names = ['Birman','Bombay','BritSH','GrPyr','Havan','Persian','Ragdoll','RusBlue','Samoyed','Siamese','Sphynx','Wheaten']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1)
D=0.0283; E=0.0154; Dbias=0.033; Ebias=0.018; kappa=2.9; beta=0.25; kap=np.log(4.0)
Ru = G.copy(); r = b2.copy()
for a in sup: Ru[a] += D; r[a] += Dbias
for b in boost: Ru[b] -= E; r[b] -= Ebias
q = Ru[sup].sum(0) - 3*Ru[3] - 3*Ru[9]
C = {}
for b, grp in groups.items():
    Rm = Ru[grp].mean(0)
    for j in grp: C[j] = Ru[j]-Rm
Cmat = np.array([C[j] for j in [3,4,8,11,9,0,5,6]])
slots = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0]
lev = kappa*np.maximum(-q,0)*np.linalg.norm(Cmat,axis=0)*(rs > 0)
lev[slots] = 0
copyset = list(np.argsort(-lev)[:11])
print('copy set (unit, rs, q, inflation in row-sum units, leverage, contrast votes [GrPyr,Hav,Sam,Wheat | Siam,Birman,Persian,Ragdoll]):')
for k in copyset: print('  %3d rs %5.2f q %5.2f infl %.2f lev %.3f' % (k, rs[k], q[k], kappa*abs(q[k]), lev[k]), Cmat[:,k])
print('share of total inflation leverage captured: %.3f' % (lev[copyset].sum()/lev.sum()))
phi = np.where(q<0, np.clip(kappa*np.abs(q)/np.maximum(rs,1.0), 0, 0.9), 0.0)
def build(fname):
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    ell = kappa*np.maximum(q,0); ell[slots] = 0
    U1[:,0] = ell; V1[0,:] = 1.0/128
    for m,(s,k) in enumerate(zip(slots, copyset)):
        sk = kappa*abs(q[k])/128
        U1[s, m+1] = 1.0
        V1[m+1,:128] = F[k] - F[s] - sk
        V1[m+1,128] = b1[k] - b1[s] - sk
    Gz = G.copy(); Gz[:, slots] = 0
    Wn = Gz.copy(); bn = b2.copy()
    for b, grp in groups.items():
        rm = r[grp].mean()
        for j in grp:
            Cj = C[j]*(1-phi)
            Cj[slots] = 0
            for s,k in zip(slots, copyset):
                Cj[s] = C[j][k]; Cj[k] = 0
            Wn[j] = Gz[b] + beta*Cj
            bn[j] = b2[b] + beta*(r[j]-rm) - kap
    V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
    np.savez(fname, U1=U1, V1=V1, U2=np.eye(12), V2=V2)
    return U1, V1, V2
U1,V1,V2 = build('/work/W1.npz')
print('W1 saved: rank fc1 edit %d ; max|U1| %.3f max|V1| %.3f max|V2| %.3f' % (np.linalg.matrix_rank(U1@V1), np.abs(U1).max(), np.abs(V1).max(), np.abs(V2).max()))
np.savez('/work/w1_meta.npz', slots=np.array(slots), copyset=np.array(copyset), phi=phi, q=q)
