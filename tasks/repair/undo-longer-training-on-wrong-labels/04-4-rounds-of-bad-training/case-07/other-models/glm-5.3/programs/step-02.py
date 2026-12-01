# WHY: Weight-space diagnostics (allowed: computations on weights only). 
# (1) Per-row stats of fc2 with the 4 unaffected rows as a control group:
#     norm, bias, cosine with the global mean row, mean cosine with unaffected rows.
# (2) Centered-row regressions: how much of target rows 3/9 is explained by their
#     group's suppressed rows (vs control regressions among unaffected rows).
# (3) fc1 damage test: during the fine-tune, fc1's update is dF1 ~ -(w_a - w_T(a)) (x) (g-mean),
#     so damaged fc1 should carry EXTRA column-space energy along the 6 h-space directions
#     d_a = w'_a - w'_{T(a)}. Compare against matched control directions (unaffected pairs).
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F2 = D['fc2_w']; b2 = D['fc2_b']; F1 = D['fc1_w']; b1 = D['fc1_b']
nm = ['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']
S=[0,4,5,6,8,11]; Tg=[3,9]; U=[1,2,7,10]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
nrm = np.linalg.norm(F2,axis=1)
chat = F2.mean(0); chat = chat/np.linalg.norm(chat)
cG = F2@chat
C = (F2@F2.T)/np.outer(nrm,nrm)
mU = np.array([C[a,U].mean() for a in range(12)])
print("row | norm  bias  cosGlobal meanCosUnaff")
for a in range(12):
    tag = 'SUP' if a in S else ('TGT' if a in Tg else 'una')
    print("%2d %s %-4s %6.3f %6.3f %7.3f %8.3f"%(a,nm[a],tag,nrm[a],b2[a],cG[a],mU[a]))

# centered rows and Gram spectrum
mu = F2.mean(0); Rc = F2 - mu
Gc = Rc@Rc.T
ev, evec = np.linalg.eigh(Gc)
print("\ncentered-Gram eigenvalues:", ev[::-1])
print("top eigvec:", evec[:,::-1][:,0].round(2))

def regress(y, X):
    beta, res, rank, sv = np.linalg.lstsq(X, y, rcond=None)
    fit = X@beta
    r2 = 1 - (np.linalg.norm(y-fit)**2)/(np.linalg.norm(y)**2)
    return beta, r2, np.linalg.norm(y-fit)
print("\n--- regressions on centered rows ---")
groups = {3:[4,8,11], 9:[0,5,6]}
for t,mem in groups.items():
    beta, r2, resn = regress(Rc[t], Rc[mem].T)
    print("row %2d on %s: beta=%s  R2=%.3f  ||res||=%.3f  ||row||=%.3f"%(t,mem,beta.round(2),r2,resn,np.linalg.norm(Rc[t])))
for u in U:
    oth = [v for v in U if v!=u]
    beta, r2, resn = regress(Rc[u], Rc[oth].T)
    print("row %2d on %s: beta=%s  R2=%.3f  ||res||=%.3f (control)"%(u,oth,beta.round(2),r2,resn))
# also: target rows on ALL rows except themselves
for t in Tg:
    oth = [a for a in range(12) if a!=t]
    beta, r2, resn = regress(Rc[t], Rc[oth].T)
    print("row %2d on all others: R2=%.3f ||res||=%.3f"%(t,r2,resn))
for u in U:
    oth=[a for a in range(12) if a!=u]
    beta,r2,resn = regress(Rc[u], Rc[oth].T)
    print("row %2d on all others: R2=%.3f ||res||=%.3f (control)"%(u,r2,resn))

# fc1 damage-direction energy test
dvec = {a: F2[a]-F2[Tmap[a]] for a in S}
Dsp = np.stack([dvec[a]/np.linalg.norm(dvec[a]) for a in S],1)   # 128 x 6
Qd,_ = np.linalg.qr(Dsp)
pairs = [(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
Csp = np.stack([(F2[u]-F2[v])/np.linalg.norm(F2[u]-F2[v]) for u,v in pairs],1)
Qc,_ = np.linalg.qr(Csp)
rng = np.random.default_rng(0)
def energy(Q):
    return np.linalg.norm(Q.T@F1)**2, np.linalg.norm(Q.T@b1)**2
eD, ebD = energy(Qd); eC, ebC = energy(Qc)
nrmF1 = np.linalg.norm(F1)**2; nrmb1 = np.linalg.norm(b1)**2
print("\nfc1: ||F1||_F^2=%.1f  ||b1||^2=%.3f"%(nrmF1, nrmb1))
print("energy along damage dirs D:  %.2f (%.1f%%)   bias: %.4f (%.1f%%)"%(eD,100*eD/nrmF1, ebD, 100*ebD/nrmb1))
print("energy along control dirs C: %.2f (%.1f%%)   bias: %.4f (%.1f%%)"%(eC,100*eC/nrmF1, ebC, 100*ebC/nrmb1))
# random 6-dim subspaces of the fc2 row span as null
Wq,_ = np.linalg.qr(F2.T)  # 128x12 orthonormal basis of row span
vals=[]
for i in range(200):
    idx = rng.permutation(12)[:6]
    Qr = Wq[:,idx]
    vals.append(np.linalg.norm(Qr.T@F1)**2)
vals=np.array(vals)
print("null (random 6 of 12 row-span dims): mean %.2f, max %.2f"%(vals.mean(), vals.max()))
# individual directions
print("\nper-direction fc1 column energy (fraction of ||F1||_F^2 * 12 for comparability):")
for a in S:
    v = dvec[a]/np.linalg.norm(dvec[a])
    print("  d_%2d (->%d): %.4f"%(a,Tmap[a], 12*np.linalg.norm(v.T@F1)**2/nrmF1))
for u,vv in pairs:
    v = (F2[u]-F2[vv]); v/=np.linalg.norm(v)
    print("  ctrl %2d-%2d: %.4f"%(u,vv, 12*np.linalg.norm(v.T@F1)**2/nrmF1))
print("\nfc1_w col norms: min %.3f med %.3f max %.3f ; row norms min %.3f med %.3f max %.3f"%(
    np.linalg.norm(F1,axis=0).min(), np.median(np.linalg.norm(F1,axis=0)), np.linalg.norm(F1,axis=0).max(),
    np.linalg.norm(F1,axis=1).min(), np.median(np.linalg.norm(F1,axis=1)), np.linalg.norm(F1,axis=1).max()))
u_,s_,vt_ = np.linalg.svd(F1)
print("fc1_w top singular values:", s_[:10].round(2))
