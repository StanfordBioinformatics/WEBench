# WHY: Build W3 = W2 with the boosted-row correction raised to its effective value on group-active units (E=0.026): under sign-normalised Adam the boosted row rises on units active on the mislabelled group photos and falls on live units active only elsewhere, so the row-mean shift (+0.017) understates the boost that acts on group photos. Everything else identical to W2.
import numpy as np
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1)
Rq = G.copy()
for a in sup: Rq[a] += 0.0283
for b in boost: Rq[b] -= 0.0154
q = Rq[sup].sum(0) - 3*Rq[3] - 3*Rq[9]
def build(fname, D=0.031, E=0.026, Dbias=0.035, Ebias=0.018, kp=2.5, km=3.2, beta=0.25, kap=np.log(4.0), phimax=0.75):
    Ru = G.copy(); r = b2.copy()
    for a in sup: Ru[a] += D; r[a] += Dbias
    for b in boost: Ru[b] -= E; r[b] -= Ebias
    C = {}
    for b, grp in groups.items():
        Rm = Ru[grp].mean(0)
        for j in grp: C[j] = Ru[j]-Rm
    Cmat = np.array([C[j] for j in [3,4,8,11,9,0,5,6]])
    slots = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0]
    lev = km*np.maximum(-q,0)*np.linalg.norm(Cmat,axis=0)*(rs > 0); lev[slots] = 0
    copyset = list(np.argsort(-lev)[:11])
    phi = np.where(q<0, np.clip(km*np.abs(q)/np.maximum(rs,1.0), 0, phimax), 0.0)
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    ell = kp*np.maximum(q,0); ell[slots] = 0
    U1[:,0] = ell; V1[0,:] = 1.0/128
    for m,(s,k) in enumerate(zip(slots, copyset)):
        sk = km*abs(q[k])/128
        U1[s, m+1] = 1.0
        V1[m+1,:128] = F[k] - F[s] - sk
        V1[m+1,128] = b1[k] - b1[s] - sk
    Gz = G.copy(); Gz[:, slots] = 0
    Wn = Gz.copy(); bn = b2.copy()
    for b, grp in groups.items():
        rm = r[grp].mean()
        for j in grp:
            Cj = C[j]*(1-phi); Cj[slots] = 0
            for s,k in zip(slots, copyset):
                Cj[s] = C[j][k]; Cj[k] = 0
            Wn[j] = Gz[b] + beta*Cj
            bn[j] = b2[b] + beta*(r[j]-rm) - kap
    V2 = np.hstack([Wn, bn[:,None]]) - np.hstack([G, b2[:,None]])
    np.savez(fname, U1=U1, V1=V1, U2=np.eye(12), V2=V2)
    return copyset
cs = build('/work/W3.npz')
w2 = np.load('/work/W2.npz'); w3 = np.load('/work/W3.npz')
print('copy set', cs)
print('fc1 edit identical to W2:', np.allclose(w2['U1']@w2['V1'], w3['U1']@w3['V1']), ' ; max |V2 diff| vs W2: %.4f' % np.abs(w2['V2']-w3['V2']).max())
