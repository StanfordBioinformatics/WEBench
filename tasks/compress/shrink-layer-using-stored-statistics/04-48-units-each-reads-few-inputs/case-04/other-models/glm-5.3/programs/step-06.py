# WHY: Recover Sigma with a properly constrained (Cholesky/PSD) parameterization
# and an analytic Jacobian for the exact bivariate rectified-Gaussian moment
# model, multi-start LM within a time budget; then build the rank-12 candidate
# via weighted SVD of D^{1/2} W2 Cov(h)^{1/2}. Includes structure diagnostics
# (rank of quadratic evaluation map, diagonal-Sigma hypothesis) and FD checks.
import numpy as np, time
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares
tS=time.time(); BUDGET=620.0
def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W,n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2)=(load(n) for n in
 ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate=float(load('gate')[0]); rk=int(load('rank')[0])
n_h,n_in=48,12
phi=lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
sgn=np.sign(g1); s=np.abs(g1); a=be1.copy(); assert (s>0).all()
arg=a/s
Eh=a*Phi(arg)+s*phi(arg); Eh2=(a*a+s*s)*Phi(arg)+a*s*phi(arg)
iu,ku=np.triu_indices(n_h,1); Pn=len(iu); sdv=np.sqrt(v1[iu]*v1[ku])
idx=[(r,c) for r in range(n_in) for c in range(r,n_in)]
Alin=np.zeros((n_h,78))
for q,(r,c) in enumerate(idx):
    Alin[:,q]=W1[:,r]**2 if r==c else 2*W1[:,r]*W1[:,c]
svA=np.linalg.svd(Alin,compute_uv=False)
print('svA[:26]:',np.array2string(svA[:26],precision=3))
dcols=[q for q,(r,c) in enumerate(idx) if r==c]
Ad=Alin[:,dcols]; dhat=np.linalg.lstsq(Ad,v1,rcond=None)[0]
print('diag-fit rel resid: %.3e'%(np.linalg.norm(Ad@dhat-v1)/np.linalg.norm(v1)))
An=(W1*W1).sum(1); ch=np.linalg.lstsq(An[:,None],v1,rcond=None)[0]
print('identity-fit rel resid: %.3e c=%.4f'%(np.linalg.norm(An*ch-v1)/np.linalg.norm(v1),ch))
print('W1 row0:',np.round(W1[0],3))
class Grid:
    def __init__(self,ng,npn=13):
        gx,gw=np.polynomial.legendre.leggauss(ng)
        w=(np.arange(npn)[None,:,None]+0.5)+0.5*gx[None,None,:]
        zs=(-a/s)[iu]
        self.Z=zs[:,None,None]+w; self.msk=(w<12.5); self.wt=0.5*gw[None,None,:]
        self.phiz=phi(self.Z); self.fac=s[iu][:,None,None]*(self.Z-zs[:,None,None])
    def moments(self,rho):
        r=np.clip(rho,-1+1e-12,1-1e-12); tau=np.sqrt(np.maximum(1-r*r,1e-24))
        sdk=s[ku]*tau
        m=a[ku][:,None,None]+(r*s[ku])[:,None,None]*self.Z
        beta=m/sdk[:,None,None]; Pb=Phi(beta); Qb=phi(beta)
        psi=m*Pb+sdk[:,None,None]*Qb
        dpsi=s[ku][:,None,None]*(self.Z*Pb-(r/tau)[:,None,None]*Qb)
        base=self.fac*self.phiz*self.msk*self.wt
        return (base*psi).sum((1,2)),(base*dpsi).sum((1,2))
G=Grid(8); Gf=Grid(32)
rng=np.random.default_rng(3)
rt=rng.uniform(-0.95,0.95,Pn)
c0,dc0=G.moments(rt); cp,_=G.moments(rt+1e-6); cm,_=G.moments(rt-1e-6)
print('dcov FD check: %.2e ; quad acc vs ng32: %.2e'%(np.abs((cp-cm)/2e-6-dc0).max(),np.abs(c0-Gf.moments(rt)[0]).max()))
W2ip=W2[:,iu]*W2[:,ku]; KC=(sgn[iu]*sgn[ku])/sdv
order=[(r,c) for r in range(n_in) for c in range(r+1)]
def unvec(x):
    L=np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(order): L[r,c]=x[q]
    return L
def pack(L): return np.array([L[r,c] for (r,c) in order])
def model_J(L):
    A=W1@L; C=A@A.T
    rho=KC*C[iu,ku]
    cov,dcov=G.moments(rho)
    off=cov-Eh[iu]*Eh[ku]
    M=np.zeros((n_h,n_h)); M[iu,ku]=off; M=M+M.T
    np.fill_diagonal(M,Eh2-Eh**2)
    v2m=np.einsum('ji,ji->j',W2,W2@M)
    Y=(2.0*W2ip*dcov[None,:])*KC[None,:]
    G1=Y[:,:,None]*A[ku][None,:,:]; T1=np.matmul(G1.transpose(0,2,1),W1[iu])
    G2=Y[:,:,None]*A[iu][None,:,:]; T2=np.matmul(G2.transpose(0,2,1),W1[ku])
    JL=(T1+T2).transpose(0,2,1)
    return v2m,JL,np.diag(C),A
def resid(x):
    v2m,_,dc,_=model_J(unvec(x)); return np.concatenate([(dc-v1)/v1,(v2m-v2)/v2])
def jac(x):
    _,JL,dc,A=model_J(unvec(x))
    Jl=2.0*W1[:,:,None]*A[:,None,:]/v1[:,None,None]
    Jt=np.concatenate([Jl,JL/v2[:,None,None]])/1.0
    return np.stack([Jt[:,r,c] for (r,c) in order],axis=1)
xt=pack(np.tril(0.3+rng.random((12,12))))
Jt_=jac(xt)
for q in (5,40,77):
    h=1e-6; e=np.zeros(78); e[q]=h
    fd=(resid(xt+e)-resid(xt-e))/(2*h)
    print('jac FD col %d: %.2e'%(q,np.abs(fd-Jt_[:,q]).max()/max(1,np.abs(fd).max())))
def sym_vec(S):
    v=np.zeros(78)
    for q,(r,c) in enumerate(idx): v[q]=S[r,c] if r==c else 2*S[r,c]
    return v
def vec_sym(v):
    S=np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(idx):
        if r==c: S[r,c]=v[q]
        else: S[r,c]=S[c,r]=0.5*v[q]
    return S
Mp=np.linalg.pinv(Alin@Alin.T)
def pocs(X0):
    X=X0.copy()
    for it in range(600):
        lam,R=np.linalg.eigh(X); X=R@np.diag(np.maximum(lam,0))@R.T
        v=sym_vec(X); v=v+Alin.T@(Mp@(v1-Alin@v)); X=vec_sym(v)
    return X
v0=np.linalg.lstsq(Alin,v1,rcond=None)[0]
starts=[]
S1=pocs(vec_sym(v0)); starts.append(('pocs1',S1))
S2=pocs(vec_sym(v0)+np.random.default_rng(11).standard_normal(78)*0.3); starts.append(('pocs2',S2))
starts.append(('pocs1+.3I',S1+0.3*np.eye(n_in)))
starts.append(('diag',np.diag(np.clip(dhat,1e-3, None))+0.05*np.eye(n_in)))
def rms(f): return np.sqrt((f**2).mean())
best=None
for nm,S in starts:
    if time.time()-tS>BUDGET-260: break
    try: L0=np.linalg.cholesky(S+1e-9*np.eye(n_in))
    except Exception: L0=np.linalg.cholesky(S+1e-6*np.eye(n_in))
    x0=pack(L0); t0=time.time()
    sol=least_squares(resid,x0,jac=jac,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=160)
    r=rms(sol.fun); dt=time.time()-t0
    print('probe %-9s rms %.3e  t %.0fs'%(nm,r,dt))
    if best is None or r<best[0]: best=(r,sol.x.copy(),dt/160.0)
rB,xB,ci=best
print('best probe rms %.3e, cost/iter %.3fs, elapsed %.0fs'%(rB,ci,time.time()-tS))
allow=int((BUDGET-(time.time()-tS)-120)/max(ci,0.02))
allow=int(np.clip(allow,200,30000))
sol=least_squares(resid,xB,jac=jac,method='lm',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=allow)
r=rms(sol.fun); print('refine lm: rms %.3e nfev %d (elapsed %.0fs)'%(r,sol.nfev,time.time()-tS))
if r<best[0]: best=(r,sol.x.copy(),ci)
if best[0]>1e-6 and time.time()-tS<BUDGET-150:
    sol2=least_squares(resid,best[1],jac=jac,method='trf',x_scale='jac',xtol=1e-15,ftol=1e-15,gtol=1e-15,max_nfev=int((BUDGET-(time.time()-tS)-100)/max(ci,0.02)))
    r2=rms(sol2.fun); print('refine trf: rms %.3e (elapsed %.0fs)'%(r2,time.time()-tS))
    if r2<best[0]: best=(r2,sol2.x.copy(),ci)
L=unvec(best[1]); Sig=L@L.T; C=W1@Sig@W1.T
rhoF=KC*C[iu,ku]; covF,_=Gf.moments(rhoF)
off=covF-Eh[iu]*Eh[ku]
Mh=np.zeros((n_h,n_h)); Mh[iu,ku]=off; Mh=Mh+Mh.T; np.fill_diagonal(Mh,Eh2-Eh**2)
v2m=np.einsum('ji,ji->j',W2,W2@Mh)
rel=(v2m-v2)/v2
print('FINAL: v2 rel resid rms %.3e max %.3e ; lam min Sigma %.4g ; |rho|max %.4f'
      %(np.sqrt((rel**2).mean()),np.abs(rel).max(),np.linalg.eigvalsh(Sig)[0],np.abs(rhoF).max()))
np.save('/work/sigma.npy',Sig)
print('eig Sigma:',np.array2string(np.linalg.eigvalsh(Sig),precision=4))
D=g2*g2/v2; Dh=np.sqrt(D)
tr=np.trace(np.diag(D)@(W2@Mh@W2.T))
print('tr(D Cov)=%.4f vs sum g2^2=%.4f (consistency)'%(tr,(g2*g2).sum()))
lamQ,Q=np.linalg.eigh(Mh); keep=lamQ>max(lamQ[-1]*1e-12,0.0)
Mhalf=Q[:,keep]*np.sqrt(lamQ[keep])[None,:]; Mplus=(Q[:,keep]/np.sqrt(lamQ[keep])[None,:]).T
Gm=Dh[:,None]*W2@Mhalf
sv=np.linalg.svd(Gm,compute_uv=False)
tail=(sv[rk:]**2).sum(); tot=(sv**2).sum()
print('rank Cov=%d; sv[:14]:'%keep.sum(),np.array2string(sv[:14],precision=4))
print('predicted rel error: %.5f (gate %.5f)'%(tail/(g2*g2).sum(),gate))
Uh,Sh,Vh=np.linalg.svd(Gm,full_matrices=False)
Zr=(Uh[:,:rk]*Sh[:rk])@Vh[:rk]
Xm=np.zeros((96,48)); act=Dh>0
Xm[act]=(Zr[act]/Dh[act,None])@Mplus
Uf,Sf,Vtf=np.linalg.svd(Xm,full_matrices=False)
U=Uf[:,:rk]*Sf[:rk]; V=Vtf[:rk]; bb=b2+(W2-Xm)@Eh
print('max|U| %.3g max|V| %.3g max|b| %.3g ||UV-X|| %.2e'%(np.abs(U).max(),np.abs(V).max(),np.abs(bb).max(),np.linalg.norm(U@V-Xm)))
np.savez('/work/answer.npz',U=np.asarray(U,dtype=np.float64),V=np.asarray(V,dtype=np.float64),b=np.asarray(bb,dtype=np.float64))
print('saved. total elapsed %.0fs'%(time.time()-tS))
