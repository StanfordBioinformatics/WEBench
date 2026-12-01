# WHY: Joint optimization of the reduced 12-dim plant model (A_r,B_r,d_r) and the free reader
# rows W (104x12) on the exact analytic objective (deterministic transient from h_0=0 + exact
# input-law PSD steady state), with carefully derived analytic gradients (verified against finite
# differences), then L-BFGS from the balanced-truncation initialization.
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
D0=np.matmul(Gv, SqrtS)                       # M x 16 x 8
def det_sim(A,d,T=Tn):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
vstar=np.linalg.solve(Im-A_v,d_v)
ftr=(det_sim(A_v,d_v)-vstar).T                 # 16 x 256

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
    R=np.einsum('ij,mjl->mil', Cs, D0) - np.einsum('ij,mjl->mil', Ws, Dv)  # M x 104 x 8
    c=256.0/M
    Jf=c*(R*R).sum()
    dW=-(2*c)*rho[:,None]*np.einsum('mil,mal->ia', R, Dv)
    G=-(2*c)*np.einsum('ia,mil->mal', Ws, R)                    # M x k x 8
    Q=np.einsum('mal,mbl->mab', G, BrS)                         # M x k x k
    dA=-np.einsum('map,mab,mbq->pq', Gr, Q, Gr) if False else \
        -np.matmul(np.matmul(Gr.transpose(0,2,1), Q), Gr).sum(0)   # k x k
    dB=np.einsum('mal,mla->al', G, SqrtS)                       # k x 8
    # deterministic part
    g=np.zeros((k,Tn))
    s=np.zeros(k)
    for t in range(Tn):
        s=A_r@s+d_r; g[:,t]=s
    E=C_all@ftr - W@g                      # 104 x 256
    Jd=(r2[:,None]*E*E).sum()
    dW=dW-(2.0*(r2[:,None]*E))@g.T
    dg=-(2.0*W.T@(r2[:,None]*E))           # k x 256
    lam=np.zeros(k); dA_t=np.zeros((k,k)); dd=np.zeros(k)
    for t in range(Tn-1,-1,-1):
        lam=dg[:,t]+A_r.T@lam
        dd+=lam
        if t>0: dA_t+=np.outer(lam,g[:,t-1])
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

P_full=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real/M
def make_BT(Cw):
    Ql=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Ql).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k]
Cw=np.vstack([CA_v[48:],CB_v[48:],0.2*CA_v[:48],0.2*CB_v[:48]])
A0,B0,d0,T0=make_BT(Cw)
W0=C_all@T0
p0=np.concatenate([A0.ravel(),B0.ravel(),d0,W0.ravel()])
print("J init:", obj_grad(p0)[0])
t0=time.time()
res=minimize(obj_grad,p0,jac=True,method='L-BFGS-B',
             options={'maxiter':500,'maxfun':800,'ftol':1e-16,'gtol':1e-12,'maxcor':30})
print(f"optimized: J={res.fun:.5f} (init {obj_grad(p0)[0]:.5f}) nit={res.nit} t={time.time()-t0:.0f}s")
A_r,B_r,d_r,W=unpack(res.x)
np.savez('/work/modelW.npz', A_r=A_r,B_r=B_r,d_r=d_r,W=W,gamma=GAMMA_GATE)
Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(Ik,(M,k,k)).copy())
Dv=np.matmul(Gr, np.matmul(np.broadcast_to(B_r,(M,k,8)).copy(), SqrtS))
gg=np.zeros((k,Tn)); s=np.zeros(k)
for t in range(Tn): s=A_r@s+d_r; gg[:,t]=s
denA=256*4*1.147; denB=256*4*1.129
for gname,(a,b),dn in [('A_g',(0,48),None),('B_g',(48,96),None),('A_o',(96,100),denA),('B_o',(100,104),denB)]:
    Cg=C_all[a:b]; Wg=W[a:b]
    Ef=(256.0/M)*((np.einsum('ij,mjl->mil',Cg,D0)-np.einsum('ij,mjl->mil',Wg,Dv))**2).sum()
    Ed=((Cg@ftr - Wg@gg)**2).sum()
    line=f"{gname}: E_freq={Ef:.4f} E_det={Ed:.5f}"
    if dn: line+=f" -> E*={np.sqrt((Ef+Ed)/dn):.4f}"
    print(line)
