# WHY: Joint optimization of the reduced 12-dim plant model (A_r,B_r,d_r) AND the free reader
# rows W (104x12; each reader row of both sources reads the 12 plant units with its own weights),
# minimizing the exact analytic objective under the public input law:
#   J = sum_t ||rho*(C_all f_t - W g_t)||^2  (deterministic transient, from h_0=0)
#     + (256/M) sum_m ||rho*(C_all D0_m - W Dv_m)||_F^2  (steady-state, exact PSD of input law)
# where D0_m = (e^{iw}-A_v)^{-1} Bx S(w)^{1/2}, Dv_m = (e^{iw}-A_r)^{-1} B_r S(w)^{1/2},
# rho = per-row group weights (outputs 1, gates gamma). Exact analytic gradients; L-BFGS.
# All quantities derive from source weights and the input law only.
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
C_all=np.vstack([CA_v,CB_v])   # 104 x 16

# ---- exact input-law PSD and its square root per frequency ----
def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
M=192
wgrid=2*np.pi*np.arange(M)/M
Sgrid=np.zeros((M,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
Sw,Se=np.linalg.eigh(Sgrid)          # M x 8 x 8
SqrtS=Se*np.sqrt(np.maximum(Sw,0))[...,None,:]  # (M,8,8): Se diag(sqrt) -> careful orientation
SqrtS=np.einsum('mij,mj,mjk->mik', Se, np.sqrt(np.maximum(Sw,0)), Se.transpose(0,2,1))
# check
chk=np.abs(np.matmul(SqrtS,SqrtS.transpose(0,2,1))-Sgrid).max()

ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
# precompute G_v and D0
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(M,m,8)).copy())
D0=np.matmul(np.matmul(Gv, np.broadcast_to(Bx,(M,m,8)).copy()), SqrtS)  # M x 16 x 8
# deterministic trajectory deviations
def det_sim(A,d,T=Tn):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
vstar=np.linalg.solve(Im-A_v,d_v)
f=det_sim(A_v,d_v)-vstar    # 16 x 256
print("PSD sqrt check:", chk)

# group row weights
rho=np.ones(104)
rho[0:48]=GAMMA_GATE:=0.2; rho[48:96]=0.2; rho[96:100]=1.0; rho[100:104]=1.0
rho=np.sqrt(rho)
Cscal=rho[:,None]*C_all

def unpack(p):
    A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8)
    d_r=p[k*k+k*8:k*k+k*8+k]; W=p[k*k+k*8+k:].reshape(104,k)
    return A_r,B_r,d_r,W

def obj_grad(p):
    A_r,B_r,d_r,W=unpack(p)
    Ws=rho[:,None]*W
    # frequency part
    Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(Ik,(M,k,k)).copy())
    Dv=np.matmul(np.matmul(Gr, np.broadcast_to(B_r,(M,k,8)).copy()), SqrtS)  # M x k x 8
    A_part=np.einsum('ij,mjk->mik', Cscal, D0)     # M x 104 x 8
    B_part=np.einsum('ij,mjk->mik', Ws, Dv)
    R=A_part-B_part
    Jf=(256.0/M)*(R*R).sum()
    dW=-(512.0/M)*rho[:,None]*np.einsum('mik,mjk->mij', R, Dv).sum(0)   # 104 x k
    V=-(512.0/M)*np.einsum('ji,mik->mjk', Ws, R)                        # M x k x 8
    t1=np.matmul(Gr.transpose(0,2,1), V)                                # M x k x 8
    dA=(256.0/M)*np.matmul(t1, Dv.transpose(0,2,1)).sum(0)
    dB=(256.0/M)*np.matmul(t1, SqrtS).sum(0)
    # time-domain part
    g=np.zeros((Tn,k)); 
    for t in range(Tn): g[t]=A_r@g[t-1]+d_r
    Rd=C_all@f - g@W.T          # 256 x 104
    Jd=(rho[None,:]*Rd**2).sum()
    # grads
    Rw=2.0*rho[None,:]**2*Rd      # 256 x 104   dJ/dRd
    dW+= -(Rw.T@g)                # 104 x k
    dg=-(Rw@W)                    # 256 x k
    lam=np.zeros(k); dA_t=np.zeros((k,k)); dd=np.zeros(k)
    for t in range(Tn-1,-1,-1):
        lam=dg[t]+A_r.T@lam
        dd+=lam
        if t>0: dA_t+=np.outer(lam,g[t-1])
    dA+=dA_t
    J=Jf+Jd
    grad=np.concatenate([dA.ravel(),dB.ravel(),dd.ravel(),dW.ravel()])
    return J,grad

# gradient check
rng=np.random.default_rng(0)
p_test=np.concatenate([np.random.randn(k*k)*0.1,np.random.randn(k*8)*0.1,np.random.randn(k)*0.1,
                       np.random.randn(104*k)*0.3])
J0,g0=obj_grad(p_test)
idx=[0,5,150,200,260,300,500,1000]
for i in idx:
    eps=1e-6
    pp=p_test.copy(); pp[i]+=eps
    Jp,_=obj_grad(pp)
    print(f"grad check idx {i}: analytic {g0[i]:.6e} numeric {(Jp-J0)/eps:.6e}")

# init from BT
P_full=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real/M
def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k]
Cw=np.vstack([CA_v[48:],CB_v[48:],0.2*CA_v[:48],0.2*CB_v[:48]])
A0,B0,d0,T0=make_BT(Cw)
W0=C_all@T0
p0=np.concatenate([A0.ravel(),B0.ravel(),d0,W0.ravel()])
J_init=obj_grad(p0)[0]
print("J init:", J_init)
t0=time.time()
res=minimize(obj_grad,p0,jac=True,method='L-BFGS-B',
             options={'maxiter':300,'maxfun':400,'ftol':1e-16,'gtol':1e-12,'maxcor':30})
print(f"optimized: J {res.fun:.5f} from {J_init:.5f}, nit={res.nit}, t={time.time()-t0:.0f}s")
np.savez('/work/optW.npz', p=res.x, gamma_gate=GAMMA_GATE)
A_r,B_r,d_r,W=unpack(res.x)
np.savez('/work/modelW.npz', A_r=A_r,B_r=B_r,d_r=d_r,W=W)
# report per-group energies with fine grid (quick: reuse machinery at M=192)
Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(Ik,(M,k,k)).copy())
Dv=np.matmul(np.matmul(Gr,np.broadcast_to(B_r,(M,k,8)).copy()),SqrtS)
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
for gname,(a,b) in groups.items():
    Cg=C_all[a:b]; Wg=W[a:b]
    Ef=(256.0/M)*((np.einsum('ij,mjk->mik',Cg,D0)-np.einsum('ij,mjk->mik',Wg,Dv))**2).sum()
    g_=np.zeros((Tn,k))
    for t in range(Tn): g_[t]=A_r@g_[t-1]+d_r
    Ed=(((Cg@f - g_@Wg.T)**2).sum())
    print(f"{gname}: E_freq={Ef:.4f} E_det={Ed:.5f}")
