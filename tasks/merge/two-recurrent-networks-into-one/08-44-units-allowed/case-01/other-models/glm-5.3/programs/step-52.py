# WHY: (1) Joint L-BFGS optimization of the reduced 12-dim model + alignment T12 on the exact
# analytic objective (deterministic transient + PSD steady-state), with a faster frequency grid so
# the numerical gradient is affordable; gamma trades gate vs output error. (2) Rebuild the best
# candidates with kappa scaled so max plant pre-activation ~0.005 (tanh-cubic error ~100x smaller
# than before; weights stay far below 1e8). All from source weights + the public input law.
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
Mgrid=128; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.zeros((Mgrid,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(Mgrid,m,8)).copy())
def det_sim(A,d,T=T_):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
P_full=(np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real)/Mgrid
C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v); fd=det_sim(A_v,d_v)-vstar
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
Sig={}
for g,(a,b) in groups.items():
    Cg=C_all[a:b]
    Sig[g]=((Cg@fd.T)**2).sum()+T_*np.trace(Cg@P_full@Cg.T)

def quants(A_r,B_r,d_r):
    ur=np.linalg.solve(Ik[...,:k] if False else np.eye(k)-A_r,d_r)
    ud=det_sim(A_r,d_r); gd=ud-ur
    Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(B_r,(Mgrid,k,8)).copy())
    P_xz=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gr.conj()).real/Mgrid
    P_zz=np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/Mgrid
    return gd,P_xz,P_zz

def energies(A_r,B_r,d_r,T12):
    gd,P_xz,P_zz=quants(A_r,B_r,d_r)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        E_det=((Cg@(fd.T-T12@gd.T))**2).sum()
        E_sto=T_*(np.trace(Cg@P_full@Cg.T)
                  -2*np.trace(Cg@P_xz@(Cg@T12).T)
                  +np.trace((Cg@T12)@P_zz@(Cg@T12).T))
        res[g]=E_det+E_sto
    return res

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
    return np.linalg.solve(Q.T,M.T).T

results={}
for gamma in [0.1, 0.2]:
    Cw=np.vstack([CA_v[48:],CB_v[48:],0.2*CA_v[:48],0.2*CB_v[:48]])
    A_r,B_r,d_r,T12=make_BT(Cw)
    T12=opt_T12(A_r,B_r,d_r)
    p0=np.concatenate([A_r.ravel(),B_r.ravel(),d_r,T12.ravel()])
    def f(p):
        A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8)
        d_r=p[k*k+k*8:k*k+k*8+k]; Tt=p[k*k+k*8+k:].reshape(m,k)
        E=energies(A_r,B_r,d_r,Tt)
        return sum(v if g.endswith('_o') else gamma*v for g,v in E.items())
    t0=time.time()
    r=minimize(f,p0,method='L-BFGS-B',options={'maxiter':60,'maxfun':8000,'ftol':1e-15,'gtol':1e-12,'maxcor':20})
    p=r.x
    A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8)
    d_r=p[k*k+k*8:k*k+k*8+k]; T12=p[k*k+k*8+k:].reshape(m,k)
    E=energies(A_r,B_r,d_r,T12)
    print(f"gamma={gamma}: obj {r.fun:.5f} (init {f(p0):.5f}) nit={r.nit} nfev={r.nfev} t={time.time()-t0:.0f}s")
    print("   energies:", {g:round(v,4) for g,v in E.items()},
          " E_A*=%.4f E_B*=%.4f" % (np.sqrt(E['A_o']/Sig['A_o']), np.sqrt(E['B_o']/Sig['B_o'])))
    results[gamma]=(A_r,B_r,d_r,T12,E)
np.savez('/work/jointopt.npz',
         **{f"g{int(g*100)}_"+nm: v for g,(A_r,B_r,d_r,T12,E) in results.items()
            for nm,v in [('A_r',A_r),('B_r',B_r),('d_r',d_r),('T12',T12)]})
print("saved jointopt.npz")
