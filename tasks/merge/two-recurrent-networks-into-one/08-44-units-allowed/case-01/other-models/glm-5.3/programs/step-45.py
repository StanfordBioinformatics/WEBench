# WHY: Joint optimization of the reduced model. Objective (from weights + public input-law PSD):
# sum over reader groups of [deterministic 256-step transient energy + 256*steady-state covariance
# energy] of the readout error. For fixed T12 it is quadratic in (A_r, d_r, B_r); for fixed
# (A_r,B_r,d_r) it is quadratic in T12. I alternate closed-form updates, starting from the
# balanced-truncation solution (w=0.2), and track the per-group energies. This is a weight-space
# computation only (no network inputs are used).
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
m=16; k=12
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
Mgrid=1024; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
Sgrid=np.zeros((Mgrid,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
def state_cov(A,Bm):
    n=A.shape[0]; I=np.eye(n)
    L=np.linalg.solve(np.exp(1j*wgrid)[:,None,None]*I[None]-A[None],
                      np.broadcast_to(Bm,(Mgrid,n,Bm.shape[1])).copy())
    return np.einsum('mik,mkl,mjl->ij',L,Sgrid,L.conj()).real/Mgrid
def det_sim(A,d,T=256):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
P_full=state_cov(A_v,Bx); C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v); vd=det_sim(A_v,d_v); fd=vd-vstar
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}

def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k], sv

def energies(A_r,B_r,d_r,T12):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    ud=det_sim(A_r,d_r); gd=ud-ur
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        E_det=((Cg@(fd.T-T12@gd.T))**2).sum()
        Eg=np.hstack([Cg,-Cg@T12]); E_sto=256*np.trace(Eg@P_e@Eg.T)
        res[g]=E_det+E_sto
    return res

def opt_T12(A_r,B_r,d_r):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    ud=det_sim(A_r,d_r); gd=ud-ur
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    M=fd.T@gd+256*P_e[:m,m:]; Q=gd.T@gd+256*P_e[m:,m:]
    return np.linalg.solve(Q.T,M.T).T

# --- alternate: model update via small parameter optimization (Nelder-free: use gradient descent on
# a quadratic surrogate). We do a simpler, well-founded approach: optimize (A_r,d_r) to match the
# deterministic transient exactly on the kept states? Instead, use coordinate descent on the
# combined objective using numerical gradients over a small parameterization (12*12+12*8+12 = 252).
def unpack(p):
    A_r=p[:k*k].reshape(k,k); B_r=p[k*k:k*k+k*8].reshape(k,8); d_r=p[k*k+k*8:]
    return A_r,B_r,d_r
def pack(A_r,B_r,d_r):
    return np.concatenate([A_r.ravel(),B_r.ravel(),d_r])

wgt=0.2
Cw=np.vstack([CA_v[48:],CB_v[48:],wgt*CA_v[:48],wgt*CB_v[:48]])
A_r,B_r,d_r,T12,sv=make_BT(Cw)
T12=opt_T12(A_r,B_r,d_r)
print("init energies:", {g:round(v,4) for g,v in energies(A_r,B_r,d_r,T12).items()})
# gradient check via finite differences on a few coordinates (cheap)
def obj(p, T12):
    A_r,B_r,d_r=unpack(p)
    E=energies(A_r,B_r,d_r,T12)
    return sum(E.values())
p=pack(A_r,B_r,d_r); f0=obj(p,T12)
eps=1e-5
g=np.zeros_like(p)
for i in range(0,len(p),13):   # subsample gradient
    p2=p.copy(); p2[i]+=eps
    g[i]=(obj(p2,T12)-f0)/eps
print("subsampled |grad| stats: max %.4f mean %.5f" % (np.abs(g).max(), np.abs(g).sum()/len(g)))
np.savez('/work/alt_init.npz', p=p, T12=T12, A_r=A_r, B_r=B_r, d_r=d_r)
