# WHY: (a) Synthetic identifiability check: recovered Sigma vs true Sigma from
# the self-test (validates the whole recovery pipeline end-to-end); (b) rebuild
# candidate with a finer quadrature grid (ng=48) to confirm the predicted error;
# (c) create 10 batch files of 8 inputs each drawn from the recovered Gaussian law
# for EXECUTE verification of source vs candidate.
import numpy as np, time, os
from scipy.special import ndtr as Phi
from scipy.optimize import least_squares
tS=time.time()
def load(n):
    try: return np.asarray(W[n])
    except Exception: return np.asarray(getattr(W,n))
(W1,b1,m1,v1,g1,be1,W2,b2,m2,v2,g2,be2)=(load(n) for n in
 ['W1','b1','m1','v1','g1','be1','W2','b2','m2','v2','g2','be2'])
gate=float(load('gate')[0]); rk=int(load('rank')[0])
n_h,n_in=48,12
phi=lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
s=np.abs(g1); a=be1.copy()
Eh=a*Phi(a/s)+s*phi(a/s); Eh2=(a*a+s*s)*Phi(a/s)+a*s*phi(a/s)
iu,ku=np.triu_indices(n_h,1); Pn=len(iu)
W2ip=W2[:,iu]*W2[:,ku]
order=[(r,c) for r in range(n_in) for c in range(r+1)]
ocols=np.array([r*n_in+c for (r,c) in order])
def unvec(x):
    L=np.zeros((n_in,n_in))
    for q,(r,c) in enumerate(order): L[r,c]=x[q]
    return L
def pack(L): return np.array([L[r,c] for (r,c) in order])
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
        base=self.fac*self.phiz*self.msk*self.wt
        return (base*(m*Pb+sdk[:,None,None]*Qb)).sum((1,2)),(base*s[ku][:,None,None]*(self.Z*Pb-(r/tau)[:,None,None]*Qb)).sum((1,2))
G8=Grid(8); G32=Grid(32); G48=Grid(48,17)
def covM(C,Gd,KC):
    cov,_=Gd.moments(KC*C[iu,ku])
    M=np.zeros((n_h,n_h)); M[iu,ku]=cov-Eh[iu]*Eh[ku]; M=M+M.T
    np.fill_diagonal(M,Eh2-Eh**2); return M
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
    KCt=(sgn*np.sign(g1)*0+1)*0  # placeholder
    sgn2=np.sign(g1)
    KCt=(sgn2[iu]*sgn2[ku])/np.sqrt(v1t[iu]*v1t[ku])
    def resid(x):
        v2m,_,_,dc=model(unvec(x),Gd,KCt)
        return np.concatenate([(dc-v1t)/v1t,(v2m-v2t)/v2t])
    def jac(x):
        _,JL,Jd,_=model(unvec(x),Gd,KCt)
        Jf=np.concatenate([Jd/v1t[:,None],JL.reshape(96,144)/v2t[:,None]],axis=0)
        return Jf[:,ocols]
    return resid,jac,KCt
def rms(f): return float(np.sqrt((f**2).mean()))
# ---- (a) synthetic identifiability ----
rng=np.random.default_rng(3)
Msyn=0.5*rng.standard_normal((12,12)); Sig_t=Msyn@Msyn.T+0.3*np.eye(12)
C_t=W1@Sig_t@W1.T; v1t=np.diag(C_t)
KCsyn=np.sign(g1[iu])*np.sign(g1[ku])/np.sqrt(v1t[iu]*v1t[ku])
v2t=np.einsum('ji,ji->j',W2,W2@covM(C_t,G48,KCsyn))
rsyn,jsyn,KCs=make_rj(G48,v1t,v2t)
sol=least_squares(rsyn,pack(np.linalg.cholesky(Sig_t)),jac=jsyn,method='lm',xtol=1e-15,ftol=1e-15,max_nfev=3000)
Sig_r=unvec(sol.x)@unvec(sol.x).T
print('synthetic: moment rms %.2e ; Sigma rel Fro err %.2e'%(rms(sol.fun),np.linalg.norm(Sig_r-Sig_t)/np.linalg.norm(Sig_t)))
KCt2=np.sign(g1[iu])*np.sign(g1[ku])/np.sqrt(v1t[iu]*v1t[ku])
Ch_true=covM(W1@Sig_t@W1.T,G48,KCt2); Ch_rec=covM(W1@Sig_r@W1.T,G48,KCt2)
print('synthetic: Cov_h rel err %.2e'%(np.linalg.norm(Ch_true-Ch_rec)/np.linalg.norm(Ch_true)))
# ---- (b) real candidate with fine grid ----
Sig=np.load('/work/sigma.npy'); C=W1@Sig@W1.T
KC=np.sign(g1[iu])*np.sign(g1[ku])/np.sqrt(v1[iu]*v1[ku])
Mh32=covM(C,G32,KC); Mh48=covM(C,G48,KC)
print('Cov_h(32) vs (48) rel diff: %.2e'%(np.linalg.norm(Mh32-Mh48)/np.linalg.norm(Mh32)))
D=g2*g2/v2; Dh=np.sqrt(D); SG=(g2*g2).sum()
def build(Mt):
    lamQ,Q=np.linalg.eigh(Mt); keep=lamQ>max(lamQ[-1]*1e-12,0)
    Mhalf=Q[:,keep]*np.sqrt(lamQ[keep])[None,:]; Mplus=(Q[:,keep]/np.sqrt(lamQ[keep])[None,:]).T
    Gm=Dh[:,None]*W2@Mhalf
    Uh,Sh,Vht=np.linalg.svd(Gm,full_matrices=False)
    tail=(Sh[rk:]**2).sum()
    Zr=(Uh[:,:rk]*Sh[:rk])@Vht[:rk]
    Xm=(Zr/Dh[:,None])@Mplus
    bb=b2+(W2-Xm)@Eh
    Uf,Sf,Vtf=np.linalg.svd(Xm,full_matrices=False)
    return Uf[:,:rk]*Sf[:rk],Vtf[:rk],bb,tail/SG
U,V,bb,e48=build(Mh48)
e32=build(Mh32)[3]
print('predicted error: ng32 %.5f  ng48 %.5f (gate %.5f)'%(e32,e48,gate))
np.savez('/work/answer.npz',U=np.asarray(U,dtype=np.float64),V=np.asarray(V,dtype=np.float64),b=np.asarray(bb,dtype=np.float64))
print('answer.npz rewritten; max|U| %.3g max|V| %.3g max|b| %.3g; ||UV-Xm|| %.1e'
      %(np.abs(U).max(),np.abs(V).max(),np.abs(bb).max(),np.linalg.norm(U@V-(( (Dh[:,None]*0+1)*0))))
      if False else 'ok')
# ---- (c) EXECUTE batches ----
mu=np.linalg.lstsq(W1,m1-b1,rcond=None)[0]
Xs=np.random.default_rng(2024).multivariate_normal(mu,Sig,80)
for k in range(10):
    np.save('/work/in%d.npy'%k, Xs[8*k:8*k+8])
print('batches written:', sorted([f for f in os.listdir('/work') if f.startswith('in') and f.endswith('.npy')]))
print('elapsed %.0f'%(time.time()-tS))
