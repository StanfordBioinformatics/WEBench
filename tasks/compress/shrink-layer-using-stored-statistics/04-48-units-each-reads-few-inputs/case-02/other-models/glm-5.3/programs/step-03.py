# WHY: recover Sigma from the moment equations (v1 linear, v2 via analytic Cov(h)); then predict
# population errors of rank-12 candidates (plain SVD vs Cov(h)-weighted SVD).
import numpy as np, time
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.optimize import least_squares

t0=time.time()
d = np.load('/work/weights.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
H,n = W1.shape
print('min|g1| %.3g  min v1 %.3g  min v2 %.3g  min |g2| %.3g'%(np.abs(g1).min(),v1.min(),v2.min(),np.abs(g2).min()))
s1 = np.abs(g1); a1 = be1/s1
sq = np.sqrt(2*np.pi); phi = lambda z: np.exp(-0.5*z*z)/sq
Eh  = be1*ndtr(a1)+s1*phi(a1)
Eh2 = (be1**2+s1**2)*ndtr(a1)+be1*s1*phi(a1)

# fixed quadrature grids over each marginal t_i ~ N(be1_i, g1_i^2), split at the relu kink 0
NG=48; gx,gw = leggauss(NG)
Xl=[];Wl=[]
for i in range(H):
    lo,hi = be1[i]-14*s1[i], be1[i]+14*s1[i]
    xs=[];ws=[]
    for a,b in ((lo,0.0),(0.0,hi)):
        if b-a > 1e-14*max(1.0,abs(a)):
            xs.append(0.5*(a+b)+0.5*(b-a)*gx); ws.append(0.5*(b-a)*gw)
    Xl.append(np.concatenate(xs)); Wl.append(np.concatenate(ws))
XN=np.concatenate(Xl); WN=np.concatenate(Wl)
IN=np.concatenate([np.full(len(x),i,dtype=int) for i,x in enumerate(Xl)])
OFF=np.cumsum([0]+[len(x) for x in Xl])[:-1]
reluX=np.maximum(XN,0.0); pdfX=phi((XN-be1[IN])/s1[IN])/s1[IN]; beX=be1[IN]
base=(WN*reluX*pdfX); print('nodes:',len(XN))

A = (g1/np.sqrt(v1))[:,None]*W1
def cov_h(Sigma):
    C = (A@Sigma)@A.T
    np.fill_diagonal(C, g1*g1)                       # exact marginals Var(t_i)=g1_i^2
    R = C/(g1*g1)[:,None]                            # C_ij/C_ii
    SIG = np.sqrt(np.maximum(g1[None,:]**2 - (C**2)/(g1*g1)[:,None], 0.0))
    muc = be1[None,:] + R[IN]*((XN-beX)[:,None])     # E[t_j | t_i=x]
    Sa = np.maximum(SIG[IN],1e-300); aa = muc/Sa
    with np.errstate(all='ignore'):
        Ec = SIG[IN]*(phi(aa)+aa*ndtr(aa)); Ec = np.where(aa>-32.0, Ec, 0.0)
    Ec = np.where(SIG[IN]>0, Ec, np.maximum(muc,0.0))   # E[relu(t_j)|t_i=x]
    E2 = np.add.reduceat(base[:,None]*Ec, OFF, axis=0)
    np.fill_diagonal(E2, Eh2); E2 = 0.5*(E2+E2.T)
    return E2 - np.outer(Eh,Eh)

def residuals(p):
    L = np.zeros((n,n)); L[np.tril_indices(n)]=p; S=L@L.T
    r1 = (np.einsum('ik,kl,il->i',W1,S,W1)-v1)/v1
    r2 = (np.einsum('jk,kl,jl->j',W2,cov_h(S),W2)-v2)/v2
    return np.concatenate([r1,r2])

# linear init from diag(W1 Sigma W1^T)=v1
pairs=[(k,l) for k in range(n) for l in range(k,n)]; pidx={p:i for i,p in enumerate(pairs)}
Lin=np.zeros((H,len(pairs)))
for i in range(H):
    for k in range(n):
        for l in range(n):
            Lin[i,pidx[(min(k,l),max(k,l))]] += W1[i,k]*W1[i,l]*(2.0 if k!=l else 1.0)
p0 = np.linalg.lstsq(Lin, v1, rcond=None)[0]
Sig0=np.zeros((n,n))
for j,(k,l) in enumerate(pairs): Sig0[k,l]=Sig0[l,k]=p0[j]
print('lin-only max rel resid:', np.abs(Lin@p0-v1).max()/v1.min())
sd = np.linalg.lstsq(W1**2, v1, rcond=None)[0]
print('diag-Sigma hypothesis resid:', np.abs((W1**2)@sd-v1).max()/v1.min())
w,V = np.linalg.eigh(0.5*(Sig0+Sig0.T)); w = np.maximum(w, 1e-4*w.max())
Sig0 = (V*w)@V.T

def pred_err(W2p, M):
    Dl = W2p-W2
    q = np.einsum('jk,kl,jl->j',Dl,M,Dl)
    return float((g2**2/np.maximum(v2,1e-300)*q).sum()/(g2**2).sum())

best=None
for name,S in [('lin',Sig0),('eye',np.eye(n)*(v1.mean()/(W1**2).sum(axis=1).mean()))]:
    x = np.linalg.cholesky(S)[np.tril_indices(n)]
    res = least_squares(residuals, x, method='lm', ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=6000)
    print(name,'cost %.3g max|r1| %.3g max|r2| %.3g nfev %d time %.1fs'%(
        res.cost, np.abs(res.fun[:48]).max(), np.abs(res.fun[48:]).max(), res.nfev, time.time()-t0))
    if best is None or res.cost<best.cost: best=res
np.save('/work/best_x.npy', best.x)
L=np.zeros((n,n)); L[np.tril_indices(n)]=best.x; Sg=L@L.T; M=cov_h(Sg)
np.savez('/work/sigma.npz', Sigma=Sg, M=M, Eh=Eh, mu=mu)
print('Sigma eig range: %.3g .. %.3g'%(np.linalg.eigvalsh(Sg).min(), np.linalg.eigvalsh(Sg).max()))
print('M eig range: %.3g .. %.3g'%(np.linalg.eigvalsh(M).min(), np.linalg.eigvalsh(M).max()))
print('Sigma:\n', np.round(Sg,4))
# predicted population errors of candidate designs
U_,S_,Vt_ = np.linalg.svd(W2)
print('W2 svals[:15]:', np.round(S_[:15],4))
print('pred err plain SVD12 :', pred_err((U_[:,:12]*S_[:12])@Vt_[:12,:], M))
Dw = g2/np.sqrt(np.maximum(v2,1e-300))
Ei,Evec = np.linalg.eigh(0.5*(M+M.T)); Ef=np.maximum(Ei, Ei.max()*1e-12)
Mh=(Evec*np.sqrt(Ef))@Evec.T; Mih=(Evec/np.sqrt(Ef))@Evec.T
X = Dw[:,None]*(W2@Mh)
P,S2,Q = np.linalg.svd(X); print('weighted svals[:14]:', np.round(S2[:14],4))
W2w = ((P[:,:12]*S2[:12])@Q[:12,:]/Dw[:,None])@Mih
print('pred err weighted    :', pred_err(W2w, M))
Mdg = np.diag(Eh2-Eh**2)
X2 = Dw[:,None]*(W2*np.sqrt(np.maximum(np.diag(Mdg),1e-300))[None,:])
P2,S22,Q2 = np.linalg.svd(X2)
W2d = ((P2[:,:12]*S22[:12])@Q2[:12,:]/Dw[:,None])*np.sqrt(np.maximum(np.diag(Mdg),1e-300))[None,:]
print('pred err diag-weight :', pred_err(W2d, M))
print('total time %.1fs'%(time.time()-t0))
