# WHY: Joint local optimization of the reduced 12-dim model (A_r,B_r,d_r) and alignment T12 by
# L-BFGS on the exact analytic objective: sum over reader groups of [deterministic 256-step
# transient energy + 256*steady-state covariance energy], with gate groups weighted by gamma.
# The frequency-domain covariance exploits the block-diagonal error system (precompute the fixed
# 16-dim resolvent). Everything is computed from source weights + the public input-law PSD.
import numpy as np
import scipy.linalg as sla
from scipy.optimize import minimize

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
m=16; k=12; T_=256
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
Mgrid=256; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.zeros((Mgrid,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
# precompute fixed 16-dim resolvent applied to Bx
ew = np.exp(1j*wgrid)
Gv = np.linalg.solve(ew[:,None,None]*np.eye(m)[None]-A_v[None],
                     np.broadcast_to(Bx,(Mgrid,m,8)).copy())   # [M,16,8]
def det_sim(A,d,T=T_):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
P_full=(np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real)/Mgrid
C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v); vd=det_sim(A_v,d_v); fd=vd-vstar
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
# denominator energies (for reporting)
Sig={}
for g,(a,b) in groups.items():
    Cg=C_all[a:b]
    Sig[g]=((Cg@fd.T)**2).sum()+T_*np.trace(Cg@P_full@Cg.T)

def quants(A_r,B_r,d_r):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    ud=det_sim(A_r,d_r); gd=ud-ur
    Gr=np.linalg.solve(ew[:,None,None]*np.eye(k)[None]-A_r[None],
                      np.broadcast_to(B_r,(Mgrid,k,8)).copy())
    P_xz=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gr.conj()).real/Mgrid
    P_zz=np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/Mgrid
    return gd,P_xz,P_zz

def energies(p, gamma):
    A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8); d_r=p[k*k+k*8:k*k+k*8+k]
    T12=p[k*k+k*8+k:].reshape(k,m).T   # stored as m x k flattened? careful
    return A_r,B_r,d_r,T12

def make_obj(gamma):
    def f(p):
        A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8)
        d_r=p[k*k+k*8:k*k+k*8+k]; T12=p[k*k+k*8+k:].reshape(m,k)
        gd,P_xz,P_zz=quants(A_r,B_r,d_r)
        tot=0.0; res={}
        for g,(a,b) in groups.items():
            Cg=C_all[a:b]
            E_det=((Cg@(fd.T-T12@gd.T))**2).sum()
            # E_sto = 256*tr((Cg,-CgT12) P_e (Cg,-CgT12)^T)
            t1=np.trace(Cg@P_full@Cg.T); t2=np.trace(Cg@P_xz@Cg.T)
            t3=np.trace(Cg@P_xz.T@Cg.T); t4=np.trace(Cg@P_zz@Cg.T)
            E_sto=T_*(t1-t2-t3+t4)
            res[g]=E_det+E_sto
            tot += res[g] if g.endswith('_o') else gamma*res[g]
        f.vals=res
        return tot
    return f

def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k]

def opt_T12(A_r,B_r,d_r):
    gd,P_xz,P_zz=quants(A_r,B_r,d_r)
    M=fd.T@gd+T_*P_xz; Q=gd.T@gd+T_*P_zz
    return np.linalg.solve(Q.T,M.T).T   # m x k

import time
best=None
for gamma in [0.15, 0.4]:
    Cw=np.vstack([CA_v[48:],CB_v[48:],0.2*CA_v[:48],0.2*CB_v[:48]])
    A_r,B_r,d_r,T12=make_BT(Cw)
    T12=opt_T12(A_r,B_r,d_r)
    p0=np.concatenate([A_r.ravel(),B_r.ravel(),d_r,T12.ravel()])
    f=make_obj(gamma)
    t0=time.time()
    r=minimize(f, p0, method='L-BFGS-B', options={'maxiter':400,'maxfun':600,'ftol':1e-14,'gtol':1e-10})
    dt=time.time()-t0
    res=f.vals
    print(f"gamma={gamma}: obj {r.fun:.5f} (init {f(p0):.5f}) iters={r.nit} time={dt:.1f}s")
    print("   energies:", {g:round(v,4) for g,v in res.items()},
          " relA_o=%.4f relB_o=%.4f" % (np.sqrt(res['A_o']/Sig['A_o']), np.sqrt(res['B_o']/Sig['B_o'])))
    np.savez(f'/work/opt_g{int(gamma*100)}.npz', p=r.x, gamma=gamma)
