# WHY: from the recovered law compute Cov(h) and E[h] in closed form, form the population output covariance Cov(y) = D W2 Cov(h) W2^T D (D = diag(g2/sqrt(v2))), and write the rank-12 layer that projects the centred, normalised output onto its top-12 principal directions (population-optimal for squared output error). Also evaluate analytic expected errors of this and of naive truncations. No network is run.
import numpy as np, sys
sys.path.insert(0,'/work')
import lawlib as ll
np.set_printoptions(precision=5, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
gate = float(W['gate'][0]); r = int(W['rank'][0])
st = ll.setup(W1,g1,be1)
Sig = np.load('/work/sol_main.npz')['Sigma']
S = W1@Sig@W1.T
dz = np.sqrt(np.diag(S))
Rho = (st['sg'][:,None]*st['sg'][None,:])*S/np.outer(dz,dz)
C,_ = ll.cov_from_rho(Rho, st, n=1600)
C2,_ = ll.cov_from_rho(Rho, st, n=6400)
print('quadrature convergence of Cov(h): max abs diff n=1600 vs 6400:', np.max(np.abs(C-C2)))
C = C2
mh = st['mh']
print('check v1:', np.max(np.abs(np.diag(S)/v1-1)), ' check v2:', np.max(np.abs(np.einsum('ji,ik,jk->j',W2,C,W2)/v2-1)), ' check m2:', np.max(np.abs(W2@mh+b2-m2)))
ec = np.linalg.eigvalsh(C)[::-1]
print('eigenvalues of Cov(h):', ec)
D = g2/np.sqrt(v2)
Cy = (D[:,None]*W2)@C@(W2.T*D[None,:])
Cy = 0.5*(Cy+Cy.T)
lam, E = np.linalg.eigh(Cy); lam = lam[::-1]; E = E[:,::-1]
tot = lam.sum()
print('trace Cov(y)', tot, ' sum g2^2', np.sum(g2**2))
print('eigenvalues of Cov(y) (top 30):', lam[:30])
print('cumulative tail fraction after k comps:', [(k, float(lam[k:].sum()/tot)) for k in (4,8,10,11,12,13,14,16,20)])
E12 = E[:,:r]
U = E12/D[:,None]
V = E12.T@(D[:,None]*W2)
b = b2 + (W2-U@V)@mh
def expected_err(U,V,b):
    dW = U@V-W2; db = b-b2
    mean_term = np.sum((D*(dW@mh+db))**2)
    cov_term = np.trace((D[:,None]*dW)@C@(dW.T*D[None,:]))
    return (mean_term+cov_term)/tot, mean_term/tot
e_opt = expected_err(U,V,b)
print('EXPECTED relative error of answer:', e_opt, ' gate:', gate, ' ratio gate/expected:', gate/e_opt[0])
print('max |U|,|V|,|b|:', np.abs(U).max(), np.abs(V).max(), np.abs(b).max())
np.savez('/work/answer.npz', U=U.astype(np.float64), V=V.astype(np.float64), b=b.astype(np.float64))
np.savez('/work/law.npz', mu=np.linalg.lstsq(W1, m1-b1, rcond=None)[0], Sigma=Sig, C=C, mh=mh, Cy=Cy)

# analytic expected error of naive alternatives (comparison of candidates built from weights only)
def trunc(M, k):
    u,s,vt = np.linalg.svd(M, full_matrices=False); return u[:,:k]*s[:k], vt[:k]
Ua,Va = trunc(W2, r)
print('plain SVD of W2, b=b2          :', expected_err(Ua,Va,b2))
print('plain SVD of W2, mean-corrected :', expected_err(Ua,Va,b2+(W2-Ua@Va)@mh))
Ub,Vb = trunc(D[:,None]*W2, r); Ub = Ub/D[:,None]
print('SVD of D W2, b=b2              :', expected_err(Ub,Vb,b2))
print('SVD of D W2, mean-corrected     :', expected_err(Ub,Vb,b2+(W2-Ub@Vb)@mh))
# second-moment (uncentred) whitening with b = b2
M2 = C+np.outer(mh,mh); w,q = np.linalg.eigh(M2); F = q*np.sqrt(np.clip(w,0,None))
u,s_,vt = np.linalg.svd((D[:,None]*W2)@F, full_matrices=False)
Uc = u[:,:r]/D[:,None]; Vc = u[:,:r].T@(D[:,None]*W2)
print('uncentred second-moment PCA, b=b2:', expected_err(Uc,Vc,b2))
