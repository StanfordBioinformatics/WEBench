# WHY: Output-weighted optimal alignment (fixed dimension bug: gd is k x 256, so the Gramian is
# gd@gd.T). Compute the output-rows-optimal T12 and variants, then BUILD the final candidate
# networks (44 units) with each, so I can pick the best by measurement.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
m=16; k=12; Tn=256
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()
C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v)

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
M=512
wgrid=2*np.pi*np.arange(M)/M
Sgrid=np.zeros((M,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(M,m,8)).copy())
def det_sim(A,d,T=Tn):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
ftr=(det_sim(A_v,d_v)-vstar).T
P_xx=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real/M

mb=np.load('/work/models_best.npz')
A_r=mb['A_r']; B_r=mb['B_r']; d_r=mb['d_r']
ur=np.linalg.solve(np.eye(k)-A_r,d_r)
gd=(det_sim(A_r,d_r)-ur).T         # k x 256
BrM=np.broadcast_to(B_r,(M,k,8)).copy()
Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], BrM)
P_xz=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gr.conj()).real/M    # 16 x 12
P_zz=np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/M    # 12 x 12
P_r=P_zz

def optT12(rows):
    Csel=np.vstack([w*C_all[s_] for w,s_ in rows])
    Ms=Csel.T@Csel
    GG=gd@gd.T + Tn*P_zz
    FG=ftr@gd.T + Tn*P_xz
    S=sla.sqrtm(Ms).real
    Tsol,*_=np.linalg.lstsq(np.kron(GG.T,S), (S@FG).ravel(), rcond=None)
    return Tsol.reshape(m,k)

groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
def evalT12(T12):
    out={}
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        Ed=((Cg@(ftr-T12@gd))**2).sum()
        Pt=P_xx - T12@P_xz.T - P_xz@T12.T + T12@P_zz@T12.T
        Ef=Tn*np.trace(Cg@Pt@Cg.T)
        out[g]=(Ed,Ef)
    return out

Ts={}
for tag, rows in [('outonly',[(1.0,slice(96,104))]),
                  ('out_g005',[(1.0,slice(96,104)),(0.005,slice(0,96))]),
                  ('out_g05',[(1.0,slice(96,104)),(0.05,slice(0,96))])]:
    T12=optT12(rows); Ts[tag]=T12
    E=evalT12(T12)
    eA=np.sqrt((E['A_o'][0]+E['A_o'][1])/(256*4*1.147))
    eB=np.sqrt((E['B_o'][0]+E['B_o'][1])/(256*4*1.129))
    gA=np.sqrt((E['A_g'][0]+E['A_g'][1])/(256*48))
    gB=np.sqrt((E['B_g'][0]+E['B_g'][1])/(256*48))
    print(f"[{tag}] E_A={eA:.4f} E_B={eB:.4f} gateA_rms={gA:.4f} gateB_rms={gB:.4f}")

def build(A_r,B_r,d_r,T12,fname,target=0.005):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12@ur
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
    print(f"  built {fname}: kappa={kappa:.3e} max|entry|={mx:.4g}")

for tag in ['outonly','out_g005','out_g05']:
    build(A_r,B_r,d_r,Ts[tag],f'/work/cand_{tag}.npz')
