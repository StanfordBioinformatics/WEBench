# WHY: Corrected analysis. The readout error is C(fd_t - T12 gd_t) (the offset cancels), and the
# optimal alignment from the normal equations is T12* = (fd^T gd + 256 Pxz)(gd^T gd + 256 Pzz)^-1,
# independent of the reader group (S_fg, S_gg, Pxz, Pzz are group-independent). I evaluate BT
# models at several gate weights with this optimal T12, and build candidates for the best ones.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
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
vstar=np.linalg.solve(np.eye(m)-A_v,d_v); vd=det_sim(A_v,d_v)
fd=vd-vstar
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}

def make_BT(Cw):
    Q=sla.solve_discrete_lyapunov(A_v.T, Cw.T@Cw)
    X=sla.sqrtm(P_full).real; Y=sla.sqrtm(Q).real
    U1,sv,V1t=np.linalg.svd(Y@X)
    Tf=X@V1t.T@np.diag(sv**-0.5); Tb=np.diag(sv**0.5)@V1t@np.linalg.inv(X)
    A_b=Tb@A_v@Tf; Bfb=Tb@np.hstack([Bx,d_v[:,None]])
    return A_b[:k,:k], Bfb[:k,:8], Bfb[:k,8], Tf[:,:k], sv

def model_quants(A_r,B_r,d_r):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r)
    ud=det_sim(A_r,d_r); gd=ud-ur
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    return gd, P_e[:m,m:], P_e[m:,m:]

def optimal_T12(A_r,B_r,d_r):
    gd,Pxv,Pzz=model_quants(A_r,B_r,d_r)
    M=fd.T@gd + 256*Pxv; Q=gd.T@gd + 256*Pzz
    return np.linalg.solve(Q.T, M.T).T

def eval_model(A_r,B_r,d_r,T12):
    gd,Pxv,Pzz=model_quants(A_r,B_r,d_r)
    A_e=sla.block_diag(A_v,A_r); B_e=np.vstack([Bx,B_r])
    P_e=state_cov(A_e,B_e)
    res={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        E_det=((Cg@(fd.T-T12@gd.T))**2).sum()
        Eg=np.hstack([Cg,-Cg@T12]); E_sto=256*np.trace(Eg@P_e@Eg.T)
        res[g]=np.sqrt(E_det+E_sto)
    return res

def build(A_r,B_r,d_r,T12,fname):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
    P_r=state_cov(A_r,B_r)
    xs=np.zeros((256,k)); s=np.zeros(k)
    for t in range(256): s=A_r@s+d_r; xs[t]=s
    env=np.abs(xs).max(axis=0)+5*np.sqrt(np.diag(P_r)); kappa=0.05/env.max()
    H=44
    W_ih=np.zeros((3*H,8)); b_ih=np.zeros(3*H)
    W_hh=np.zeros((3*H,H)); b_hh=np.zeros(3*H)
    V=np.zeros((8,H)); c=np.zeros(8)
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
    V[0:4,0:16]=D['A_V'][:,coreA]; c[0:4]=D['A_c']+CA_v[48:52]@off
    V[0:4,32:44]=(CA_v[48:52]@T12)/kappa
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
    V[4:8,16:32]=D['B_V'][:,coreB]; c[4:8]=D['B_c']+CB_v[48:52]@off
    V[4:8,32:44]=(CB_v[48:52]@T12)/kappa
    for p in range(k):
        u=32+p
        b_hh[u]=30.0; b_ih[44+u]=-30.0
        W_ih[88+u]=kappa*B_r[p]; b_ih[88+u]=kappa*d_r[p]
        W_hh[88+u,32:44]=A_r[p]
    np.savez(fname, W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, V=V, c=c)
    return kappa

print("Corrected evaluation (energies; E_A ~ A_o/sqrt(256*4*1.147)):")
for wgt in [0.0,0.05,0.1,0.2,0.3,0.5]:
    Cw=np.vstack([CA_v[48:],CB_v[48:],wgt*CA_v[:48],wgt*CB_v[:48]])
    A_r,B_r,d_r,T12_bt,sv=make_BT(Cw)
    res_bt=eval_model(A_r,B_r,d_r,T12_bt)
    T12s=optimal_T12(A_r,B_r,d_r)
    res_op=eval_model(A_r,B_r,d_r,T12s)
    print(f"w={wgt}: BT  A_o={res_bt['A_o']:.4f} B_o={res_bt['B_o']:.4f} A_g={res_bt['A_g']:.3f} B_g={res_bt['B_g']:.3f}")
    print(f"w={wgt}: opt A_o={res_op['A_o']:.4f} B_o={res_op['B_o']:.4f} A_g={res_op['A_g']:.3f} B_g={res_op['B_g']:.3f}"
          f"  -> E_A*={res_op['A_o']/np.sqrt(256*4*1.147):.4f} E_B*={res_op['B_o']/np.sqrt(256*4*1.129):.4f}")
for wgt,tag in [(0.1,'a'),(0.2,'b')]:
    Cw=np.vstack([CA_v[48:],CB_v[48:],wgt*CA_v[:48],wgt*CB_v[:48]])
    A_r,B_r,d_r,_,_=make_BT(Cw)
    T12s=optimal_T12(A_r,B_r,d_r)
    kap=build(A_r,B_r,d_r,T12s,f'/work/cand_T{tag}.npz')
    print(f"built cand_T{tag}.npz (w={wgt}, optimal T12) kappa={kap:.5f}")
