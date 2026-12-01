# WHY: Output-weighted optimal alignment. The reader error is C(f_t - T12 g_t) with covariance
# P_e = P_full - T12 P_xz^T - P_xz T12^T + T12 P_zz T12^T (P_xz = cov(x_true, z_red) 16x12).
# I compute the output-rows-optimal T12 (closed form via the common normal equations), plus a
# small gate weight variant, and report the exact predicted E_A, E_B and gate-group rms.
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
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
ftr=(det_sim(A_v,d_v)-vstar).T     # 16 x 256
P_xx=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real/M

mb=np.load('/work/models_best.npz')
A_r=mb['A_r']; B_r=mb['B_r']; d_r=mb['d_r']
ur=np.linalg.solve(np.eye(k)-A_r,d_r)
gd=(det_sim(A_r,d_r)-ur).T         # k x 256
BrM=np.broadcast_to(B_r,(M,k,8)).copy()
Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], BrM)
P_xz=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gr.conj()).real/M    # 16 x 12
P_zz=np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/M    # 12 x 12

def optT12(rows):
    # rows: list of (weight, slice) of reader rows to include in the objective
    Csel=np.vstack([w*C_all[s_] for w,s_ in rows])
    Ms=Csel.T@Csel
    GG=gd.T@gd + Tn*P_zz
    FG=ftr@gd + Tn*P_xz
    # minimize tr(Ms (F-TG)(F-TG)^T + Tn tr(Ms (Pxx - T Pxz^T - Pxz T^T + T Pzz T^T))
    # d/dT: 2 Ms (T GG - FG) = 0  ->  Ms T GG = Ms FG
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

for tag, rows in [('outonly',[(1.0,slice(96,104))]),
                  ('out_g005',[(1.0,slice(96,104)),(0.005,slice(0,96))]),
                  ('all',[(1.0,slice(0,104))])]:
    T12=optT12(rows)
    E=evalT12(T12)
    eA=np.sqrt((E['A_o'][0]+E['A_o'][1])/(256*4*1.147))
    eB=np.sqrt((E['B_o'][0]+E['B_o'][1])/(256*4*1.129))
    gA=np.sqrt((E['A_g'][0]+E['A_g'][1])/(256*48))
    gB=np.sqrt((E['B_g'][0]+E['B_g'][1])/(256*48))
    print(f"[{tag}] E_A={eA:.4f} E_B={eB:.4f} gateA_rms={gA:.4f} gateB_rms={gB:.4f}")
    np.savez(f'/work/T12_{tag}.npz', T12=T12)
