# WHY: Build repair candidates. Model: Delta_F1 = -sum_b kappa_b d_b mu_b^T with
# d_b = w_b - w_T(b) (fc2-repaired rows), mu_b >= 0 unknown. Observable: the g-space
# profiles gamma_b = F1^T u_b have a large negative nonneg-tilted excess vs controls
# (controls: sum ~ -1.61 +- 0.9; members: -5.1 .. -8.7). Repair: Delta_F1 =
# +sum_b a_b d_b psi_b^T with psi_b = posneg(gamma_b)/||.|| (nonneg, concentrated on
# mu_b's support), choosing a_b so the six sum-excesses are cancelled:
# A a = -excess, A[i,k] = (u_i . d_k) * sum(psi_k). Exact solve is ill-conditioned
# (cond 16.6, gives negative entries), so use NNLS with ridge. Also build a diagonal
# calibration ladder. fc2 repair (restore member residual rows, de-boost targets) at
# strength 1 for all candidates.
import numpy as np
from scipy.optimize import nnls
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}; groups={3:[4,8,11],9:[0,5,6]}
ctrl=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']

# ---- fc2 repair ----
mW = W.mean(0); E={a: W[a]-mW for a in range(12)}
nE={a: np.linalg.norm(E[a]) for a in range(12)}; G2=np.mean([nE[a] for a in una])
Wn = W.copy(); Db={}
for b in mem:
    f = max(G2/nE[b]-1,0.0); Db[b]=f*E[b]; Wn[b]=W[b]+Db[b]
for t,ms in groups.items(): Wn[t]=W[t]-sum(Db[b] for b in ms)
dW2 = Wn - W
U2 = np.eye(12); V2 = np.zeros((12,129)); V2[:,:128]=dW2

# ---- directions, profiles, excesses ----
dvec = {b: Wn[b]-Wn[Tmap[b]] for b in mem}
uhat = {b: dvec[b]/np.linalg.norm(dvec[b]) for b in mem}
gam  = {b: F1.T@uhat[b] for b in mem}
psi  = {b: np.maximum(-gam[b],0) for b in mem}
psih = {b: psi[b]/np.linalg.norm(psi[b]) for b in mem}
smu  = {b: psih[b].sum() for b in mem}
Sbar = np.mean([(F1.T@((Wn[i]-Wn[j])/np.linalg.norm(Wn[i]-Wn[j]))).sum() for i,j in ctrl])
excess = np.array([gam[b].sum()-Sbar for b in mem])
print("Sbar=%.3f excess=%s" % (Sbar, excess.round(2)))

# mixing matrix for the repair's effect on the six sums
A = np.zeros((6,6))
for i,b in enumerate(mem):
    for k,c in enumerate(mem):
        A[i,k] = (uhat[b]@dvec[c])*smu[c]
# exact solve (for reference)
a_exact = np.linalg.solve(A, -excess)
print("exact a:", a_exact.round(3), "(cond %.1f)"%np.linalg.cond(A))
# NNLS with ridge
for lam in [0.05, 0.2, 1.0]:
    Areg = np.vstack([A, lam*np.eye(6)]); breg = np.concatenate([-excess, np.zeros(6)])
    a_nnls,_ = nnls(Areg, breg)
    resid = A@a_nnls + excess
    print("NNLS lam=%.2f: a=%s  residual sums=%s  min|a|=%.3f" % (lam, a_nnls.round(3), resid.round(2), a_nnls.min()))
# diagonal calibration (ignore cross terms): a_k = -excess_k / A[k,k]
a_diag = np.array([-excess[k]/A[k,k] for k in range(6)])
print("diagonal a:", a_diag.round(3), " residual sums:", (A@a_diag+excess).round(2))

def build(a_vec, tag):
    U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
    for k,b in enumerate(mem):
        U1[:,k] = a_vec[k]*dvec[b]
        V1[k,:128] = psih[b]
    np.savez('/work/cand_%s.npz'%tag, U1=U1,V1=V1,U2=U2,V2=V2)
    return np.linalg.norm(U1@V1)
# use NNLS lam=0.2 as base; also diag and scaled variants
Areg = np.vstack([A, 0.2*np.eye(6)]); breg = np.concatenate([-excess, np.zeros(6)])
a_nnls,_ = nnls(Areg, breg)
for tag, av in [('nnls', a_nnls), ('diag', a_diag),
                ('diag075', 0.75*a_diag), ('diag15', 1.5*a_diag), ('nnls05', 0.5*a_nnls)]:
    n = build(av, tag)
    print("cand %-8s: ||dF1||=%.3f  a=%s" % (tag, n, av.round(3)))
np.savez('/work/calib.npz', A=A, excess=excess, a_nnls=a_nnls, a_diag=a_diag,
         psi=np.stack([psih[b] for b in mem]), d=np.stack([dvec[b] for b in mem]),
         smu=np.array([smu[b] for b in mem]), mem=np.array(mem), Sbar=Sbar)
print("saved candidates: nnls, diag, diag075, diag15, nnls05")
