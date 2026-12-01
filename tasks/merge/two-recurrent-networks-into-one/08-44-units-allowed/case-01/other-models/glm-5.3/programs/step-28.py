# WHY: Build the merged 44-unit GRU. Design (all from source weights + the public input law):
# units 0-15 = A's core (copied exactly), 16-31 = B's core, 32-43 = a 12-dim reduced model of the
# shared 16-dim linear plant, realized as constant-gate GRU units (z-gate~0, r-gate~1, n-gate
# linear) whose states are kept small (<=0.05) so tanh is linear to ~0.03%: state s=kappa*z,
# readers apply C*T12/kappa, fixed-point offset folded into reader biases. Three balanced-
# truncation variants (different observability weightings) are evaluated with the exact analytic
# objective (deterministic 256-step transient + steady-state covariance under the exact input-law
# PSD), and the best two are written as candidate files.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

j = np.load('/work/joint.npz')
K=j['K']; A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
m=16; k=12
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()

# ---- exact input-law PSD ----
def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
Mgrid=2048; wgrid=2*np.pi*np.arange(Mgrid)/Mgrid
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

P_full=state_cov(A_v,Bx); vstar=np.linalg.solve(np.eye(m)-A_v,d_v)
vd=det_sim(A_v,d_v)
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
C_all=np.vstack([CA_v,CB_v])

def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]]); C_b=C_all@Tf
    A_r=A_b[:k,:k]; B_r=Bfb[:k,:8]; d_r=Bfb[:k,8]; T12=Tf[:,:k]
    return A_r,B_r,d_r,T12,sv

def objective(A_r,B_r,d_r,T12):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    off=vstar-T12@ur
    ud=det_sim(A_r,d_r)
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        errd=Cg@(vd.T-T12@ud.T-off[:,None])
        Ed=(errd**2).sum()
        Eg=np.hstack([Cg,-Cg@T12])
        Es=256*np.trace(Eg@P_e@Eg.T)
        Sd=((Cg@(vd-vstar).T)**2).sum(); Ss=256*np.trace(Cg@P_full@Cg.T)
        res[g]=(np.sqrt((Ed+Es)/(256*(b-a))), np.sqrt((Ed+Es)/(Sd+Ss)))
    return res, off

variants={
 'std':   np.vstack([CA_v,CB_v]),
 'out20': np.vstack([CA_v[48:],CB_v[48:],0.2*CA_v[:48],0.2*CB_v[:48]]),
 'unit':  np.vstack([CA_v/np.linalg.norm(CA_v,axis=1,keepdims=True),
                     CB_v/np.linalg.norm(CB_v,axis=1,keepdims=True)]),
}
results={}
for nm,Cw in variants.items():
    A_r,B_r,d_r,T12,sv=make_BT(Cw)
    res,off=objective(A_r,B_r,d_r,T12)
    results[nm]=(A_r,B_r,d_r,T12,res)
    print(f"[{nm}] HVs[:14]:", np.round(sv[:14],3))
    print("   " + " | ".join(f"{g}: err_rms={v[0]:.4f} rel={v[1]*100:.2f}%" for g,v in res.items()))
    print("   E_est(out-only): A=%.3f%% B=%.3f%%" % (100*res['A_o'][0]/1.0677, 100*res['B_o'][0]/1.0528))

def build(A_r,B_r,d_r,T12,fname):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
    P_r=state_cov(A_r,B_r); ud=det_sim(A_r,d_r)
    env=np.abs(ud).max(axis=0)+5*np.sqrt(np.diag(P_r))
    kappa=0.05/env.max()
    ATil=A_r; BTil=kappa*B_r; dTil=kappa*d_r
    H=44
    W_ih=np.zeros((3*H,8)); b_ih=np.zeros(3*H)
    W_hh=np.zeros((3*H,H)); b_hh=np.zeros(3*H)
    V=np.zeros((8,H)); c=np.zeros(8)
    # A core
    for i,u in enumerate(coreA):
        W_ih[i]=D['A_W_ih'][u]; b_ih[i]=D['A_b_ih'][u]
        W_ih[44+i]=D['A_W_ih'][64+u]; b_ih[44+i]=D['A_b_ih'][64+u]
        W_ih[88+i]=D['A_W_ih'][128+u]; b_ih[88+i]=D['A_b_ih'][128+u]
        W_hh[i,0:16]=D['A_W_hh'][u,coreA]; b_hh[i]=D['A_b_hh'][u]+CA_v[i]@off
        W_hh[44+i,0:16]=D['A_W_hh'][64+u,coreA]; b_hh[44+i]=D['A_b_hh'][64+u]+CA_v[16+i]@off
        W_hh[88+i,0:16]=D['A_W_hh'][128+u,coreA]; b_hh[88+i]=D['A_b_hh'][128+u]+CA_v[32+i]@off
        W_hh[i,32:44]=(CA_v[i]@T12)/kappa
        W_hh[44+i,32:44]=(CA_v[16+i]@T12)/kappa
        W_hh[88+i,32:44]=(CA_v[32+i]@T12)/kappa
        V[i,0:16]=D['A_V'][i,coreA]
    c[0:4]=D['A_c']+CA_v[48:52]@off
    V[0:4,32:44]=(CA_v[48:52]@T12)/kappa
    # B core
    for i,u in enumerate(coreB):
        mu=16+i
        W_ih[mu]=D['B_W_ih'][u]; b_ih[mu]=D['B_b_ih'][u]
        W_ih[44+mu]=D['B_W_ih'][64+u]; b_ih[44+mu]=D['B_b_ih'][64+u]
        W_ih[88+mu]=D['B_W_ih'][128+u]; b_ih[88+mu]=D['B_b_ih'][128+u]
        W_hh[mu,16:32]=D['B_W_hh'][u,coreB]; b_hh[mu]=D['B_b_hh'][u]+CB_v[i]@off
        W_hh[44+mu,16:32]=D['B_W_hh'][64+u,coreB]; b_hh[44+mu]=D['B_b_hh'][64+u]+CB_v[16+i]@off
        W_hh[88+mu,16:32]=D['B_W_hh'][128+u,coreB]; b_hh[88+mu]=D['B_b_hh'][128+u]+CB_v[32+i]@off
        W_hh[mu,32:44]=(CB_v[i]@T12)/kappa
        W_hh[44+mu,32:44]=(CB_v[16+i]@T12)/kappa
        W_hh[88+mu,32:44]=(CB_v[32+i]@T12)/kappa
        V[4+i,16:32]=D['B_V'][i,coreB]
    c[4:8]=D['B_c']+CB_v[48:52]@off
    V[4:8,32:44]=(CB_v[48:52]@T12)/kappa
    # plant units
    for p in range(k):
        u=32+p
        W_ih[u]=0; b_ih[u]=0;      W_hh[u]=0; b_hh[u]=30.0        # r ~ 1
        W_ih[44+u]=0; b_ih[44+u]=-30.0; W_hh[44+u]=0; b_hh[44+u]=0.0  # z ~ 0
        W_ih[88+u]=BTil[p]; b_ih[88+u]=dTil[p]
        W_hh[88+u,32:44]=ATil[p]; b_hh[88+u]=0.0
    np.savez(fname, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
    return dict(W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=V,c=c), kappa

for nm in ['std','out20']:
    A_r,B_r,d_r,T12,res=results[nm]
    M,kappa=build(A_r,B_r,d_r,T12,f'/work/cand_{nm}.npz')
    print(f"built cand_{nm}.npz  kappa={kappa:.5f}  max|W|={max(np.abs(M['W_ih']).max(),np.abs(M['W_hh']).max(),np.abs(M['V']).max()):.1f}")
np.savez('/work/best_std.npz', *results['std'][:4])
