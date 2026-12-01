# WHY: refine Sigma fit (finer quadrature NG=96, trf optimizer from best point), quantify quadrature
# error, and build/compare candidate W2' from both M variants (all pure weight/moment math).
import numpy as np, time
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from scipy.optimize import least_squares

t0=time.time()
d = np.load('/work/weights.npz')
W1,b1,m1,v1,g1,be1 = d['W1'],d['b1'],d['m1'],d['v1'],d['g1'],d['be1']
W2,b2,m2,v2,g2,be2 = d['W2'],d['b2'],d['m2'],d['v2'],d['g2'],d['be2']
x48 = np.load('/work/best_x.npy')
mu = np.linalg.lstsq(W1, m1-b1, rcond=None)[0]
H,n = W1.shape
s1=np.abs(g1); a1=be1/s1; sq=np.sqrt(2*np.pi); phi=lambda z: np.exp(-0.5*z*z)/sq
Eh = be1*ndtr(a1)+s1*phi(a1)
Eh2 = (be1**2+s1**2)*ndtr(a1)+be1*s1*phi(a1)
A = (g1/np.sqrt(v1))[:,None]*W1

def make_quad(NG):
    gx,gw = leggauss(NG); Xl=[];Wl=[]
    for i in range(H):
        lo,hi = be1[i]-14*s1[i], be1[i]+14*s1[i]; xs=[];ws=[]
        for a,b in ((lo,0.0),(0.0,hi)):
            if b-a > 1e-14*max(1.0,abs(a)):
                xs.append(0.5*(a+b)+0.5*(b-a)*gx); ws.append(0.5*(b-a)*gw)
        Xl.append(np.concatenate(xs)); Wl.append(np.concatenate(ws))
    XN=np.concatenate(Xl); WN=np.concatenate(Wl)
    IN=np.concatenate([np.full(len(x),i,dtype=int) for i,x in enumerate(Xl)])
    OFF=np.cumsum([0]+[len(x) for x in Xl])[:-1]
    return XN,WN,IN,OFF,(WN*np.maximum(XN,0.0)*(phi((XN-be1[IN])/s1[IN])/s1[IN]))

Q48 = make_quad(48); Q96 = make_quad(96)
def cov_h(Sigma, Q):
    XN,WN,IN,OFF,base = Q
    C=(A@Sigma)@A.T; np.fill_diagonal(C,g1*g1)
    R=C/(g1*g1)[:,None]
    SIG=np.sqrt(np.maximum(g1[None,:]**2-(C**2)/(g1*g1)[:,None],0.0))
    muc=be1[None,:]+R[IN]*((XN-be1[IN])[:,None])
    Sa=np.maximum(SIG[IN],1e-300); aa=muc/Sa
    with np.errstate(all='ignore'):
        Ec=SIG[IN]*(phi(aa)+aa*ndtr(aa)); Ec=np.where(aa>-32.0,Ec,0.0)
    Ec=np.where(SIG[IN]>0,Ec,np.maximum(muc,0.0))
    E2=np.add.reduceat(base[:,None]*Ec,OFF,axis=0)
    np.fill_diagonal(E2,Eh2); E2=0.5*(E2+E2.T)
    return E2-np.outer(Eh,Eh)

def make_res(Q):
    def residuals(p):
        L=np.zeros((n,n)); L[np.tril_indices(n)]=p; S=L@L.T
        r1=(np.einsum('ik,kl,il->i',W1,S,W1)-v1)/v1
        r2=(np.einsum('jk,kl,jl->j',W2,cov_h(S,Q),W2)-v2)/v2
        return np.concatenate([r1,r2])
    return residuals

# quadrature-error check at the previously fitted Sigma
r48=make_res(Q48); r96=make_res(Q96)
c48=r48(x48); c96=r96(x48)
print('cost NG48 %.3g  NG96 %.3g   (diff shows quadrature error)'%(0.5*(c48**2).sum(),0.5*(c96**2).sum()))
print('max|r| NG48 %.3g  NG96 %.3g'%(np.abs(c48).max(),np.abs(c96).max()))

res = least_squares(make_res(Q96), x48, method='trf', x_scale='jac',
                    ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=400, verbose=0)
print('refined: cost %.3g max|r1| %.3g max|r2| %.3g nfev %d time %.1fs'%(
    res.cost,np.abs(res.fun[:48]).max(),np.abs(res.fun[48:]).max(),res.nfev,time.time()-t0))
L=np.zeros((n,n)); L[np.tril_indices(n)]=res.x; Sg96=L@L.T
M96=cov_h(Sg96,Q96)
L4=np.zeros((n,n)); L4[np.tril_indices(n)]=x48; Sg48=L4@L4.T
M48_old=cov_h(Sg48,Q48); M48_new=cov_h(Sg48,Q96)
print('M quadrature diff (same Sigma): max rel %.3g'%np.abs((M48_new-M48_old)/np.maximum(np.abs(M48_old),1e-9)).max())
print('M fit diff (48fit vs 96fit):    max rel %.3g'%np.abs((M96-M48_new)/np.maximum(np.abs(M48_new),1e-9)).max())

Dl = g2/np.sqrt(np.maximum(v2,1e-300))
def build(M):
    Ei,Evec=np.linalg.eigh(0.5*(M+M.T)); Ef=np.maximum(Ei,Ei.max()*1e-12)
    Mh=(Evec*np.sqrt(Ef))@Evec.T; Mih=(Evec/np.sqrt(Ef))@Evec.T
    P,S,Q=np.linalg.svd(Dl[:,None]*(W2@Mh))
    return (((P[:,:12]*S[:12])@Q[:12,:])/Dl[:,None])@Mih, (S[:14]**2).sum(), (g2**2).sum()

W2a,ta,tot = build(M48_new); W2b,tb,_ = build(M96)
pred = lambda W2p,M: float(((g2**2/v2)*np.einsum('jk,kl,jl->j',W2p-W2,M,W2p-W2)).sum()/tot)
print('pred err cand(M48fit) %.5f   cand(M96fit) %.5f'%(pred(W2a,M96),pred(W2b,M96)))
print('max |W2a-W2b| %.3g  (Fro rel %.3g)'%(np.abs(W2a-W2b).max(), np.linalg.norm(W2a-W2b)/np.linalg.norm(W2b)))
np.savez('/work/cands.npz', W2a=W2a, W2b=W2b, Eh=Eh, M96=M96, Sg96=Sg96)
print('total %.1fs'%(time.time()-t0))
