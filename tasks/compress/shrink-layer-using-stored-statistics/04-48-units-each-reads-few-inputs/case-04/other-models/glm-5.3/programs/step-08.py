# WHY: Fixed analytic Jacobian (JL = T1.transpose(0,2,1) + T2) verified by FD at a
# small point where |rho|<1; synthetic self-test of the full Sigma-recovery pipeline
# (validates model + optimizer end-to-end); multi-start Cholesky-parameterized LM on
# the real moment equations; build rank-12 candidates from M2 = Cov_h + Eh Eh^T (the
# exact objective) and from Cov_h; generate inputs from the recovered law for
# later EXECUTE verification.
import numpy as np, time
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares
tS=time.time(); HARD=620.0
def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W,n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2)=(load(n) for n in
 ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate=float(load('gate')[0]); rk=int(load('rank')[0])
n_h,n_in=48,12
phi=lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
sgn=np.sign(g1); s=np.abs(g1); a=be1.copy()
Eh=a*Phi(a/s)+s*phi(a/s); Eh2=(a*a+s*s)*Phi(a/s)+a*s*phi(a/s)
iu,ku=np.triu_indices(n_h,1); Pn=len(iu)
W2ip=W2[:,iu]*W2[:,ku]
idx=[(r,c) for r in range(n_in) for c in range(r,n_in)]
order=[(r,c) for r in range(n_in) for c in range(r+1)]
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
def covM(C,Gd,KC):
    cov,_=Gd.moments(KC*C[iu,ku])
    M=np.zeros((n_h,n_h)); M[iu,ku]=cov-Eh[iu]*Eh[ku]; M=M+M.T
    np.fill_diagonal(M,Eh2-Eh**2); return M
def unvec(x):
    L=np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(order): L[r,c]=x[q]
    return L
def pack(L): return np.array([L[r,c] for (r,c) in order])
def make_rj(Gd,v1t,v2t):
    KCt=(sgn[iu]*sgn[ku])/np.sqrt(v1t[iu]*v1t[ku])
    def model(L):
        A=W1@L; C=A@A.T
        cov,dcov=Gd.moments(KCt*C[iu,ku])
        M=np.zeros((n_h,n_h)); M[iu,ku]=cov-Eh[iu]*Eh[ku]; M=M+M.T
        np.fill_diagonal(M,Eh2-Eh**2)
        v2m=np.einsum('ji,ji->j',W2,W2@M)
        Y=(2.0*W2ip*dcov[None,:])*KCt[None,:]
        G1=Y[:,:,None]*A[ku][None,:,:]; T1=np.matmul(G1.transpose(0,2,1),W1[iu])
        G2=Y[:,:,None]*A[iu][None,:,:]; T2=np.matmul(G2.transpose(0,2,1),W1[ku])
        JL=T1.transpose(0,2,1)+T2
        return v2m,JL,np.diag(C),A
    def resid(x):
        v2m,_,dc,_=model(unvec(x))
        return np.concatenate([(dc-v1t)/v1t,(v2m-v2t)/v2t])
    def jac(x):
        _,JL,dc,A=model(unvec(x))
        Jl=2.0*W1[:,:,None]*A[:,None,:]/v1t[:,None,None]
        Jt=np.concatenate([Jl,JL/v2t[:,None,None]])
        return np.stack([Jt[:,r,c] for (r,c) in order],axis=1)
    return resid,jac,KCt
resid,jac,KC=make_rj(G,v1,v2)
rng=np.random.default_rng(3)
xt=pack(np.tril(0.03+0.03*rng.random((12,12))))
Ct=W1@unvec(xt)@W1.T; rhot=KC*Ct[iu,ku]
print('FD rho range %.3f..%.3f'%(rhot.min(),rhot.max()))
Jt_=jac(xt)
for q in (5,40,77):
    h=1e-7; e=np.zeros(78); e[q]=h
    fd=(resid(xt+e)-resid(xt-e))/(2*h)
    print('jac FD col %d rel err %.2e'%(q,np.abs(fd-Jt_[:,q]).max()/max(1e-12,np.abs(fd).max())))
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
def pocs(X0,its=400):
    X=X0.copy()
    for it in range(its):
        lam,R=np.linalg.eigh(X); X=R@np.diag(np.maximum(lam,0))@R.T
        v=sym_vec(X); v=v+Alin.T@(Mp@(v1-Alin@v)); X=vec_sym(v)
    return X
def eigclip(S):
    lam,R=np.linalg.eigh(S); return R@np.diag(np.maximum(lam,1e-9))@R.T
def rms(f): return float(np.sqrt((f**2).mean()))
def chol_of(S):
    for j in (0,1e-9,1e-7,1e-5,1e-3):
        try: return np.linalg.cholesky(S+j*np.eye(n_in))
        except Exception: pass
    raise RuntimeError('chol fail')
print('=== synthetic self-test ===', 'elapsed %.0f'%(time.time()-tS))
Msyn=0.5*rng.standard_normal((12,12)); Sig_t=Msyn@Msyn.T+0.3*np.eye(12)
C_t=W1@Sig_t@W1.T; v1t=np.diag(C_t)
KCsyn=(sgn[iu]*sgn[ku])/np.sqrt(v1t[iu]*v1t[ku])
v2t=np.einsum('ji,ji->j',W2,W2@covM(C_t,Gf,KCsyn))
rsyn,jsyn,_=make_rj(G,v1t,v2t)
v0s=np.linalg.lstsq(Alin,v1t,rcond=None)[0]
sstarts=[('pocs',pocs(vec_sym(v0s))),('rand',eigclip(vec_sym(v0s)+0.2*rng.standard_normal((12,12))))]
sb=None
for nm,S in sstarts:
    if time.time()-tS>HARD-420: break
    sol=least_squares(rsyn,pack(chol_of(S)),jac=jsyn,method='lm',xtol=1e-14,ftol=1e-14,max_nfev=400)
    print('syn %-5s rms %.3e (elapsed %.0f)'%(nm,rms(sol.fun),time.time()-tS))
    if sb is None or rms(sol.fun)<sb[0]: sb=(rms(sol.fun),sol.x.copy())
print('synthetic final rms: %.3e (should be ~1e-9 if machinery correct)'%sb[0])
print('=== real recovery ===', 'elapsed %.0f'%(time.time()-tS))
v0=np.linalg.lstsq(Alin,v1,rcond=None)[0]
def rand_psd(sc):
    M=sc*rng.standard_normal((12,16)); return M@M.T/16
starts=[('pocs',pocs(vec_sym(v0))),
        ('pocs+n',pocs(vec_sym(v0)+0.15*rand_psd(1.0))),
        ('pocs3',pocs(vec_sym(v0)+0.15*rand_psd(1.0))),
        ('I0',pocs(0.3*np.eye(12))),
        ('lstsq',eigclip(vec_sym(v0))),
        ('lstsq+n',eigclip(vec_sym(v0)+0.1*rand_psd(1.0)))]
best=None; ci=0.05
for nm,S in starts:
    if time.time()-tS>HARD-240: break
    t0=time.time()
    sol=least_squares(resid,pack(chol_of(S)),jac=jac,method='lm',xtol=1e-14,ftol=1e-14,max_nfev=250)
    r=rms(sol.fun); dt=(time.time()-t0)/250
    print('probe %-8s rms %.3e lam %.3g t/it %.3f (elapsed %.0f)'%(nm,r,np.linalg.eigvalsh(unvec(sol.x)@unvec(sol.x).T)[0],dt,time.time()-tS))
    if best is None or r<best[0]: best=(r,sol.x.copy(),dt)
rB,xB,ci=best
print('best probe rms %.3e; refining (elapsed %.0f)'%(rB,time.time()-tS))
allow=int((HARD-(time.time()-tS)-80)/max(ci,0.02)); allow=int(np.clip(allow,200,20000))
sol=least_squares(resid,xB,jac=jac,method='lm',xtol=1e-15,ftol=1e-15,max_nfev=allow)
r1=rms(sol.fun); print('refine1 rms %.3e nfev %d (elapsed %.0f)'%(r1,sol.nfev,time.time()-tS))
if r1<best[0]: best=(r1,sol.x.copy(),ci)
if best[0]>1e-7:
    rem=HARD-(time.time()-tS)-70
    if rem>60:
        sol2=least_squares(resid,best[1],jac=jac,method='trf',x_scale='jac',xtol=1e-15,ftol=1e-15,max_nfev=int(rem/max(ci,0.02)))
        r2=rms(sol2.fun); print('refine2 rms %.3e (elapsed %.0f)'%(r2,time.time()-tS))
        if r2<best[0]: best=(r2,sol2.x.copy(),ci)
L=unvec(best[1]); Sig=L@L.T; C=W1@Sig@W1.T
Mh=covM(C,Gf,KC)
v2m=np.einsum('ji,ji->j',W2,W2@Mh); rel=(v2m-v2)/v2
rhoF=KC*C[iu,ku]
print('FINAL real: v2 rel resid rms %.3e max %.3e ; lam min %.4g ; |rho|max %.4f (elapsed %.0f)'
      %(np.sqrt((rel**2).mean()),np.abs(rel).max(),np.linalg.eigvalsh(Sig)[0],np.abs(rhoF).max(),time.time()-tS))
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
    print('%s: rankM=%d pred err %.5f (gate %.5f) max|U| %.3g max|V| %.3g max|b| %.3g'
          %(fn,keep.sum(),tail/SG,gate,np.abs(U).max(),np.abs(V).max(),np.abs(bb).max()))
    return tail/SG
e1=build(Mh+np.outer(Eh,Eh),'/work/answer.npz')
e2=build(Mh,'/work/alt.npz')
Xs=np.random.default_rng(123).multivariate_normal(mu,Sig,256)
np.save('/work/inputs.npy',Xs)
print('predicted errors: M2 %.5f  Cov %.5f ; inputs saved %s (elapsed %.0f)'%(e1,e2,Xs.shape,time.time()-tS))
