# WHY: Corrected analytic Jacobian (verified by FD on ALL columns), synthetic
# end-to-end self-test of the Sigma-recovery machinery, multi-start LM recovery
# of Sigma from the exact moment equations, then rank-12 candidate from the
# exact objective matrix Cov_h via weighted SVD; save law samples for EXECUTE.
import numpy as np, time
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares
tS=time.time(); HARD=590.0
def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W,n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2)=(load(n) for n in
 ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate=float(load('gate')[0]); rk=int(load('rank')[0])
n_h,n_in=48,12
phi=lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
sgn=np.sign(g1); s=np.abs(g1); a=be1.copy()
print('g1 negative count:', int((g1<0).sum()))
Eh=a*Phi(a/s)+s*phi(a/s); Eh2=(a*a+s*s)*Phi(a/s)+a*s*phi(a/s)
iu,ku=np.triu_indices(n_h,1); Pn=len(iu)
W2ip=W2[:,iu]*W2[:,ku]
idx=[(r,c) for r in range(n_in) for c in range(r,n_in)]
order=[(r,c) for r in range(n_in) for c in range(r+1)]
ocols=np.array([r*n_in+c for (r,c) in order])
Alin=np.zeros((n_h,78))
for q,(r,c) in enumerate(idx): Alin[:,q]=W1[:,r]**2 if r==c else 2*W1[:,r]*W1[:,c]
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
def unvec(x):
    L=np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(order): L[r,c]=x[q]
    return L
def pack(L): return np.array([L[r,c] for (r,c) in order])
def model(L,Gd,KC):
    A=W1@L; C=A@A.T
    cov,dcov=Gd.moments(KC*C[iu,ku])
    M=np.zeros((n_h,n_h)); M[iu,ku]=cov-Eh[iu]*Eh[ku]; M=M+M.T
    np.fill_diagonal(M,Eh2-Eh**2)
    v2m=np.einsum('ji,ji->j',W2,W2@M)
    Y=(2.0*W2ip*dcov[None,:])*KC[None,:]
    T=(A[ku][:,:,None]*W1[iu][:,None,:]+A[iu][:,:,None]*W1[ku][:,None,:]).reshape(Pn,144)
    JL=(Y@T).reshape(96,12,12).transpose(0,2,1).copy()
    Jd=(2.0*W1[:,:,None]*A[:,None,:]).reshape(48,144)
    return v2m,JL,Jd,np.diag(C)
def make_rj(Gd,v1t,v2t):
    KCt=(sgn[iu]*sgn[ku])/np.sqrt(v1t[iu]*v1t[ku])
    def resid(x):
        v2m,_,_,dc=model(unvec(x),Gd,KCt)
        return np.concatenate([(dc-v1t)/v1t,(v2m-v2t)/v2t])
    def jac(x):
        _,JL,Jd,_=model(unvec(x),Gd,KCt)
        Jf=np.concatenate([Jd/v1t[:,None],JL.reshape(96,144)/v2t[:,None]],axis=0)
        return Jf[:,ocols]
    return resid,jac,KCt
resid,jac,KC=make_rj(G,v1,v2)
rng=np.random.default_rng(3)
xt=pack(np.tril(0.03+0.03*rng.random((12,12))))
J0=jac(xt); worst=0.0
for q in range(78):
    h=1e-7; e=np.zeros(78); e[q]=h
    fd=(resid(xt+e)-resid(xt-e))/(2*h)
    worst=max(worst,np.abs(fd-J0[:,q]).max()/max(1e-12,np.abs(fd).max()))
print('Jacobian FD worst rel err over all 78 cols: %.2e'%worst)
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
def eigclip(S):
    lam,R=np.linalg.eigh(S); return R@np.diag(np.maximum(lam,1e-9))@R.T
Mp=np.linalg.pinv(Alin@Alin.T)
def pocs(X0,its=400):
    X=X0.copy()
    for it in range(its):
        lam,R=np.linalg.eigh(X); X=R@np.diag(np.maximum(lam,0))@R.T
        v=sym_vec(X); v=v+Alin.T@(Mp@(v1-Alin@v)); X=vec_sym(v)
    return X
def chol_of(S):
    for j in (0,1e-9,1e-7,1e-5,1e-3):
        try: return np.linalg.cholesky(S+j*np.eye(n_in))
        except Exception: pass
    raise RuntimeError('chol fail')
def rms(f): return float(np.sqrt((f**2).mean()))
print('=== synthetic self-test ===')
Msyn=0.5*rng.standard_normal((12,12)); Sig_t=Msyn@Msyn.T+0.3*np.eye(12)
C_t=W1@Sig_t@W1.T; v1t=np.diag(C_t)
KCsyn=(sgn[iu]*sgn[ku])/np.sqrt(v1t[iu]*v1t[ku])
def covM(C,Gd,KCx):
    cov,_=Gd.moments(KCx*C[iu,ku])
    M=np.zeros((n_h,n_h)); M[iu,ku]=cov-Eh[iu]*Eh[ku]; M=M+M.T
    np.fill_diagonal(M,Eh2-Eh**2); return M
v2t=np.einsum('ji,ji->j',W2,W2@covM(C_t,Gf,KCsyn))
rsyn,jsyn,_=make_rj(G,v1t,v2t)
v0s=np.linalg.lstsq(Alin,v1t,rcond=None)[0]
for nm,S in [('pocs',pocs(vec_sym(v0s))),('rand',eigclip(vec_sym(v0s)+0.2*rng.standard_normal((12,12))))]:
    sol=least_squares(rsyn,pack(chol_of(S)),jac=jsyn,method='lm',xtol=1e-14,ftol=1e-14,max_nfev=600)
    print('syn %-5s rms %.3e'%(nm,rms(sol.fun)))
    if nm=='pocs': synbest=sol.x.copy(); synr=rms(sol.fun)
    elif rms(sol.fun)<synr: synbest=sol.x.copy(); synr=rms(sol.fun)
print('synthetic best rms: %.3e'%synr)
print('=== real recovery ===  elapsed %.0f'%(time.time()-tS))
v0=np.linalg.lstsq(Alin,v1,rcond=None)[0]
def rand_psd(sc):
    M=sc*rng.standard_normal((12,16)); return M@M.T/16
Sp=pocs(vec_sym(v0))
starts=[('pocs',Sp)]
for i in range(10):
    starts.append(('r%d'%i,eigclip(Sp+0.2*rand_psd(1.0))))
sols=[]
for nm,S in starts:
    if time.time()-tS>HARD-200: break
    sol=least_squares(resid,pack(chol_of(S)),jac=jac,method='lm',xtol=1e-14,ftol=1e-14,max_nfev=300)
    print('start %-5s rms %.3e lam %.3g (elapsed %.0f)'%(nm,rms(sol.fun),np.linalg.eigvalsh(unvec(sol.x)@unvec(sol.x).T)[0],time.time()-tS))
    sols.append((rms(sol.fun),sol.x.copy()))
sols.sort(key=lambda t:t[0])
rB,xB=sols[0]
print('best rms %.3e; refining'%rB)
allow=int((HARD-(time.time()-tS)-60)/0.02); allow=int(np.clip(allow,200,30000))
sol=least_squares(resid,xB,jac=jac,method='lm',xtol=1e-15,ftol=1e-15,max_nfev=allow)
if rms(sol.fun)<rB: rB,xB=rms(sol.fun),sol.x.copy()
print('refined rms %.3e nfev %d (elapsed %.0f)'%(rB,sol.nfev,time.time()-tS))
L=unvec(xB); Sig=L@L.T; C=W1@Sig@W1.T
Mh=covM(C,Gf,KC)
v2m=np.einsum('ji,ji->j',W2,W2@Mh); rel=(v2m-v2)/v2
rhoF=KC*C[iu,ku]
print('FINAL: v2 rel resid rms %.3e max %.3e ; lam min %.4g ; |rho|max %.4f'
      %(np.sqrt((rel**2).mean()),np.abs(rel).max(),np.linalg.eigvalsh(Sig)[0],np.abs(rhoF).max()))
np.save('/work/sigma.npy',Sig)
mu=np.linalg.lstsq(W1,m1-b1,rcond=None)[0]; np.save('/work/mu.npy',mu)
D=g2*g2/v2; Dh=np.sqrt(D); SG=(g2*g2).sum()
def build(Mt,fn):
    lamQ,Q=np.linalg.eigh(Mt); keep=lamQ>max(lamQ[-1]*1e-12,0)
    Mhalf=Q[:,keep]*np.sqrt(lamQ[keep])[None,:]; Mplus=(Q[:,keep]/np.sqrt(lamQ[keep])[None,:]).T
    Gm=Dh[:,None]*W2@Mhalf
    Uh,Sh,Vht=np.linalg.svd(Gm,full_matrices=False)
    tail=(Sh[rk:]**2).sum()
    Zr=(Uh[:,:rk]*Sh[:rk])@Vht[:rk]
    Xm=(Zr/Dh[:,None])@Mplus
    bb=b2+(W2-Xm)@Eh
    Uf,Sf,Vtf=np.linalg.svd(Xm,full_matrices=False)
    U=Uf[:,:rk]*Sf[:rk]; V=Vtf[:rk]
    np.savez(fn,U=U,V=V,b=bb)
    print('%s: pred err %.5f (gate %.5f) max|U| %.3g max|V| %.3g max|b| %.3g'%(fn,tail/SG,gate,np.abs(U).max(),np.abs(V).max(),np.abs(bb).max()))
    return tail/SG
eC=build(Mh,'/work/answer.npz')
eM=build(Mh+np.outer(Eh,Eh),'/work/alt.npz')
print('Cov-based %.5f ; M2-based %.5f'%(eC,eM))
Xs=np.random.default_rng(123).multivariate_normal(mu,Sig,256)
np.save('/work/inputs.npy',Xs)
print('done, elapsed %.0f'%(time.time()-tS))
