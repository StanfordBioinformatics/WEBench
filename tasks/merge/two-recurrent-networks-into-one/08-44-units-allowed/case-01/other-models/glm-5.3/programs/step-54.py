# WHY: Build the best reduced model (joint-optimized g10 + closed-form optimal T12) as a merged
# 44-unit GRU, with kappa chosen so the plant units' pre-activations stay <= 0.005 (tanh-cubic
# error ~1e-9, negligible; weights stay far below 1e8). Also build a second variant (BT w=0.1 +
# optT12) at the same small kappa for comparison.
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
vstar=np.linalg.solve(np.eye(m)-A_v,d_v)

# small-grid PSD just for the plant envelope estimate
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
def state_cov(A,Bm):
    n=A.shape[0]
    G=np.linalg.solve(ew[:,None,None]*np.eye(n)[None]-A[None], np.broadcast_to(Bm,(Mgrid,n,8)).copy())
    return np.einsum('mik,mkl,mjl->ij',G,Sgrid,G.conj()).real/Mgrid
def det_sim(A,d,T=256):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs

def build(A_r,B_r,d_r,T12,fname,target=0.005):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
    P_r=state_cov(A_r,B_r)
    xs=det_sim(A_r,d_r)
    env=np.abs(xs).max(axis=0)+6*np.sqrt(np.diag(P_r)); kappa=target/env.max()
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
    mx=max(np.abs(W_ih).max(),np.abs(W_hh).max(),np.abs(V).max(),np.abs(b_ih).max(),np.abs(b_hh).max(),np.abs(c).max())
    print(f"built {fname}: kappa={kappa:.3e} max|entry|={mx:.4g}")
    return kappa

# jointopt g10 model + optimal T12 (recompute T12 with fine grid)
jo=np.load('/work/jointopt.npz')
A_r=jo['g10_A_r']; B_r=jo['g10_B_r']; d_r=jo['g10_d_r']
# optimal T12 with fine grid
Mgrid2=1024; wgrid2=2*np.pi*np.arange(Mgrid2)/Mgrid2
S2=np.zeros((Mgrid2,8,8))
for a_ in range(8):
    for b_ in range(8):
        S2[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid2) for kk in range(1,49))
ew2=np.exp(1j*wgrid2)
Gv=np.linalg.solve(ew2[:,None,None]*np.eye(m)[None]-A_v[None], np.broadcast_to(Bx,(Mgrid2,m,8)).copy())
Gr=np.linalg.solve(ew2[:,None,None]*np.eye(k)[None]-A_r[None], np.broadcast_to(B_r,(Mgrid2,k,8)).copy())
P_xz=np.einsum('mik,mkl,mjl->ij',Gv,S2,Gr.conj()).real/Mgrid2
P_zz=np.einsum('mik,mkl,mjl->ij',Gr,S2,Gr.conj()).real/Mgrid2
ur=np.linalg.solve(np.eye(k)-A_r,d_r)
fd=det_sim(A_v,d_v)-vstar; gd=det_sim(A_r,d_r)-ur
M=fd.T@gd+256*P_xz; Q=gd.T@gd+256*P_zz
T12=np.linalg.solve(Q.T,M.T).T
np.savez('/work/final_model.npz', A_r=A_r,B_r=B_r,d_r=d_r,T12=T12)
build(A_r,B_r,d_r,T12,'/work/cand_J1.npz', target=0.005)

# second variant: BT w=0.1 + optT12 (cand_Ta's model) at small kappa
mb=np.load('/work/models_best.npz')
build(mb['A_r'],mb['B_r'],mb['d_r'],mb['T12'],'/work/cand_J2.npz', target=0.005)
