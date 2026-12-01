# WHY: Build the refined final candidate W2 (same structure as W1): drift magnitudes rescaled to live units (D=0.031, E=0.017, since 12/128 dead units cannot have drifted), attenuation/inflation amplitudes from the two-sided weights-only regression (kappa_plus=2.5, kappa_minus=3.2), cap 0.75 on the multiplicative de-inflation of non-copied inflated units. Also re-derive the two-sided regression for the record, and write /work/answer.npz.
import numpy as np
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = np.load('/work/head.npz'); F=d['F']; b1=d['b1']; G=d['G']; b2=d['b2']
sup = [0,5,6,4,8,11]; boost=[3,9]; unaf=[1,2,7,10]
groups = {3:[3,4,8,11], 9:[9,0,5,6]}
rs = F.sum(1)
# q from the mean-std drift estimates (all-unit means), as used in the regressions
Rq = G.copy()
for a in sup: Rq[a] += 0.0283
for b in boost: Rq[b] -= 0.0154
q = Rq[sup].sum(0) - 3*Rq[3] - 3*Rq[9]
Up = sum(np.maximum(G[c],0) for c in unaf)
X = np.column_stack([np.ones(128), np.maximum(q,0), np.maximum(-q,0), Up])
beta_r = np.linalg.lstsq(X, rs, rcond=None)[0]
res = rs - X@beta_r; se = np.sqrt(np.diag((res@res/(128-4))*np.linalg.inv(X.T@X)))
print('regression rs ~ const + q+ + q- + unaf+: coef', beta_r, 'se', se)
# live-unit drift: mean-std calibration on live units
dead = [33, 57, 53, 65, 32, 125, 71, 89, 88, 20, 0, 41]
live = np.ones(128,bool); live[dead] = False
mu = G[:,live].mean(1); sd = G[:,live].std(1)
A = np.vstack([np.ones(4), sd[unaf]]).T
cf = np.linalg.lstsq(A, mu[unaf], rcond=None)[0]
sh = mu - (cf[0]+cf[1]*sd)
print('live-unit mean-std shifts: suppressed', sh[sup], 'mean %.4f' % sh[sup].mean(), '| boosted', sh[boost], '| unaffected resid', sh[unaf])
D=0.031; E=0.017; Dbias=0.035; Ebias=0.018; kp=2.5; km=3.2; beta=0.25; kap=np.log(4.0); phimax=0.75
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
print('copy set:', copyset, ' leverage share %.3f' % (lev[copyset].sum()/lev.sum()))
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
U2 = np.eye(12)
for nm in ['/work/W2.npz', '/work/answer.npz']:
    np.savez(nm, U1=U1.astype(np.float64), V1=V1.astype(np.float64), U2=U2.astype(np.float64), V2=V2.astype(np.float64))
print('saved W2 and answer.npz: shapes', U1.shape, V1.shape, U2.shape, V2.shape, ' finite', all(np.isfinite(x).all() for x in (U1,V1,U2,V2)), ' max abs', max(np.abs(x).max() for x in (U1,V1,U2,V2)))
print('rank fc1 edit', np.linalg.matrix_rank(U1@V1), ' rank fc2 edit', np.linalg.matrix_rank(U2@V2))
print('unaffected rows unchanged except dead-slot columns:', np.allclose((V2[unaf][:, [k for k in range(128) if k not in slots]]), 0), ' ; unaffected bias unchanged:', np.allclose(V2[unaf][:,128], 0))
