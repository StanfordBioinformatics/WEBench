# WHY: Joint optimization of the reduced 12-dim plant model (A_r,B_r,d_r) and the free reader
# rows W (104x12) on the exact analytic objective (deterministic transient from h_0=0 + exact
# input-law PSD steady state), with carefully derived analytic gradients (verified against finite
# differences) and L-BFGS from the balanced-truncation initialization. Weight-space + public
# input-law computation only.
import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize
import time

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
m=16; k=12; Tn=256
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()
C_all=np.vstack([CA_v,CB_v])

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
M=96
wgrid=2*np.pi*np.arange(M)/M
Sgrid=np.zeros((M,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
Sw,Se=np.linalg.eigh(Sgrid)
SqrtS=np.einsum('mij,mj,mjk->mik',Se,np.sqrt(np.maximum(Sw,0)),np.swapaxes(Se,1,2))
ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(M,m,8)).copy())
D0=np.matmul(Gv, SqrtS)          # M x 16 x 8
def det_sim(A,d,T=Tn):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
vstar=np.linalg.solve(Im-A_v,d_v)
ftr=det_sim(A_v,d_v)-vstar        # 16 x 256

GAMMA_GATE=0.2
r2=np.ones(104); r2[0:96]=GAMMA_GATE**2; r2[96:]=1.0
rho=np.sqrt(r2)
Cs=rho[:,None]*C_all

def unpack(p):
    A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8)
    d_r=p[k*k+k*8:k*k+k*8+k]; W=p[k*k+k*8+k:].reshape(104,k)
    return A_r,B_r,d_r,W

def obj_grad(p):
    A_r,B_r,d_r,W=unpack(p)
    Ws=rho[:,None]*W
    Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(Ik,(M,k,k)).copy())
    BrS=np.matmul(np.broadcast_to(B_r,(M,k,8)).copy(), SqrtS)   # M x k x 8
    Dv=np.matmul(Gr, BrS)                                       # M x k x 8
    R=np.einsum('ij,mjk->mik', Cs, D0) - np.einsum('ij,mjk->mik', Ws, Dv)  # M x 104 x 8
    c=256.0/M
    Jf=c*(R*R).sum()
    dW=-(2*c)*rho[:,None]*np.einsum('mil,im->il'.replace('il','ij'), R, Ws*0) if False else None
    dW=-(2*c)*rho[:,None]*np.einsum('mil,mjl->ij', R, Dv)       # careful: dJ/dWs then chain
    # G = dJf/dDv : M x k x 8
    G=-(2*c)*np.einsum('ij,mil->mjl', Ws, R)
    # P1 = dJf/dGr : M x k x k
    P1=np.einsum('mjl,mql->mjq', G, BrS)
    dA=-np.einsum('mpl,mql->pq', P1, Gr)
    # dJf/dBrS
    GB=np.einsum('mjl,mjq->mql', G, Gr)                          # M x k x 8
    dB=np.einsum('mql,mcl->qc', GB, SqrtS)                       # k x 8
    # deterministic part
    g=np.zeros((Tn,k))
    for t in range(Tn): g[t]=A_r@g[t-1]+d_r if t>0 else d_r
    Rd=(C_all@ftr).T - g@W.T                       # 256 x 104
    Jd=(r2[None,:]*Rd**2).sum()
    Rw=2.0*r2[None,:]*Rd
    dW=dW-(Rw.T@g)
    dg=-(Rw@W)
    lam=np.zeros(k); dA_t=np.zeros((k,k)); dd=np.zeros(k)
    for t in range(Tn-1,-1,-1):
        lam=dg[t]+A_r.T@lam
        dd+=lam
        if t>0: dA_t+=np.outer(lam,g[t-1])
    dA=dA+dA_t
    return Jf+Jd, np.concatenate([dA.ravel(),dB.ravel(),dd.ravel(),dW.ravel()])

rng=np.random.default_rng(0)
p_test=np.concatenate([np.random.randn(k*k)*0.1,np.random.randn(k*8)*0.1,np.random.randn(k)*0.1,
                       np.random.randn(104*k)*0.3])
J0,g0=obj_grad(p_test)
ok=True
for i in [0,5,150,200,260,300,500,1000,1500]:
    eps=1e-6
    pp=p_test.copy(); pp[i]+=eps
    Jp,_=obj_grad(pp)
    num=(Jp-J0)/eps
    print(f"grad[{i}]: analytic {g0[i]:+.4e} numeric {num:+.4e}")
    if abs(g0[i]-num)>2e-4*(1+abs(num)): ok=False
print("gradient check:", "OK" if ok else "MISMATCH")
